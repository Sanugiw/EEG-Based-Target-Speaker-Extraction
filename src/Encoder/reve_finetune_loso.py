"""Leave-one-subject-out fine-tuning of REVE for AASD Left/Right attention.

Follows the REVE paper's recipe: a classification head is first trained with
the encoder frozen (linear-probe phase), then low-rank adapters (LoRA) are
added to every attention projection (``to_qkv``/``to_out``) and trained
together with the head, with Mixup, warmup, reduce-on-plateau, and early
stopping.

Folds: ``--n-test-subjects`` subjects are drawn at random (seeded). In
``loso`` mode each of them is held out in turn and the model is fine-tuned on
the remaining 17; in ``group`` mode they are held out together. Early stopping
and model selection use a fraction of trials from the training subjects only;
the test subject is never used for any choice.

Baselines evaluated on the same folds:
* ``frozen_probe``: logistic regression on frozen REVE features (layer 22,
  channel tokens averaged over time) trained on the training subjects;
* ``bandpower``: logistic regression on log band power.

Example (long; run inside tmux):
    PYTHONPATH=src python src/Encoder/reve_finetune_loso.py --n-test-subjects 5
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")  # training and baselines run on the GPU

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

from Encoder.analyze_reve_embeddings import collect_windows, resolve_positions
from Encoder.band_power import log_band_power
from Encoder.reve_cross_subject import bootstrap_ci
from Encoder.reve_preprocessing import NORMALIZATION_MODES


ALL_SUBJECTS = [f"S{i}" for i in range(1, 19)]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank update (Hu et al., 2022)."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)  # starts as an exact no-op
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.up(self.down(self.dropout(x))) * self.scale


def add_lora(reve, rank, alpha, dropout):
    for attention, _ in reve.transformer.layers:
        attention.to_qkv = LoRALinear(attention.to_qkv, rank, alpha, dropout)
        attention.to_out = LoRALinear(attention.to_out, rank, alpha, dropout)


class ReveClassifier(nn.Module):
    """REVE encoder with a "channels" head: time-averaged channel tokens -> linear."""

    def __init__(self, reve, n_channels, dropout):
        super().__init__()
        self.reve = reve
        dim = reve.config.embed_dim
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_channels * dim, 2))

    def forward(self, eeg, positions):
        latent = self.reve(eeg, pos=positions.expand(eeg.size(0), -1, -1))
        return self.head(self.norm(latent.mean(dim=2)).flatten(1))

    def lora_parameters(self):
        return [p for n, p in self.reve.named_parameters() if ".down." in n or ".up." in n]

    def head_parameters(self):
        return list(self.norm.parameters()) + list(self.head.parameters())

    def trainable_state(self):
        """Only the parameters that fine-tuning changes (LoRA, norm, head)."""
        return {
            name: tensor.detach().clone()
            for name, tensor in self.state_dict().items()
            if ".down." in name or ".up." in name or name.startswith(("norm.", "head."))
        }


def load_dataset(data_root, subjects, window_seconds, normalization, seed, device):
    """All windows of all subjects as one float16 tensor (kept on ``device``)."""
    eeg, labels, subject_ids, trials = [], [], [], []
    for subject in subjects:
        windows, y, _, metadata, _ = collect_windows(
            data_root, [subject], window_seconds, window_seconds, 0.0, 0, seed, normalization
        )
        eeg.append(windows.to(torch.float16))
        labels.append(y)
        subject_ids += [subject] * len(y)
        trials.append(np.array([record["trial"] for record in metadata]))
        log(f"  {subject}: {len(y)} windows (Right={int(y.sum())})")
    return (
        torch.cat(eeg).to(device),
        np.concatenate(labels),
        np.array(subject_ids),
        np.concatenate(trials),
    )


def split_validation_trials(subject_ids, trials, train_subjects, fraction, rng):
    """Hold out a random ``fraction`` of each training subject's trials."""
    validation = np.zeros(len(trials), dtype=bool)
    for subject in train_subjects:
        mask = subject_ids == subject
        subject_trials = np.unique(trials[mask])
        n_val = max(1, round(fraction * len(subject_trials)))
        chosen = rng.choice(subject_trials, size=n_val, replace=False)
        validation |= mask & np.isin(trials, chosen)
    return validation


@torch.no_grad()
def predict(model, eeg, positions, indices, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(indices), batch_size):
        batch = eeg[indices[start:start + batch_size]].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            logits = model(batch, positions)
        predictions.append(logits.argmax(1).cpu())
    return torch.cat(predictions).numpy()


def run_epoch(model, optimizer, eeg, labels_t, positions, indices, args, rng, warmup=None, limit=None):
    """One training epoch with Mixup; returns the mean loss."""
    model.train()
    order = rng.permutation(indices)
    losses = []
    n_batches = len(order) // args.batch_size
    for step in range(n_batches if limit is None else min(n_batches, limit)):
        batch_idx = order[step * args.batch_size:(step + 1) * args.batch_size]
        batch = eeg[batch_idx].float()
        target = labels_t[batch_idx]
        lam = 1.0
        if args.mixup_alpha > 0:
            lam = float(rng.beta(args.mixup_alpha, args.mixup_alpha))
            permutation = torch.from_numpy(rng.permutation(len(batch_idx))).to(batch.device)
            batch = lam * batch + (1 - lam) * batch[permutation]
            target_b = target[permutation]
        if warmup is not None:
            warmup(step, n_batches)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            logits = model(batch, positions)
        logits = logits.float()
        loss = lam * F.cross_entropy(logits, target)
        if lam < 1.0:
            loss = loss + (1 - lam) * F.cross_entropy(logits, target_b)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.grad_clip
        )
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def evaluate(model, eeg, positions, labels, indices, batch_size):
    predictions = predict(model, eeg, positions, indices, batch_size)
    return float(balanced_accuracy_score(labels[indices], predictions)), predictions


def finetune_fold(base_reve, eeg, labels, trials, subject_ids, positions, train_idx, val_idx, test_idx, args, fold_seed):
    """Two-phase fine-tuning; returns metrics, the history, and the best trainable state."""
    torch.manual_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)
    reve = copy.deepcopy(base_reve)
    add_lora(reve, args.lora_rank, args.lora_alpha, args.lora_dropout)
    model = ReveClassifier(reve, eeg.shape[1], args.head_dropout).to(eeg.device)
    labels_t = torch.from_numpy(labels).to(eeg.device)
    history = []

    def record(phase, epoch, loss):
        val_acc, _ = evaluate(model, eeg, positions, labels, val_idx, args.eval_batch_size)
        test_acc, _ = evaluate(model, eeg, positions, labels, test_idx, args.eval_batch_size)
        history.append({"phase": phase, "epoch": epoch, "train_loss": loss,
                        "val_bal_acc": val_acc, "test_bal_acc_monitor_only": test_acc})
        log(f"    {phase} epoch {epoch}: loss {loss:.4f} | val {val_acc:.3f} | test(monitor) {test_acc:.3f}")
        return val_acc

    # Phase 1: encoder frozen, head only.
    for parameter in model.reve.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.AdamW(model.head_parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    for epoch in range(1, args.epochs_head + 1):
        loss = run_epoch(model, optimizer, eeg, labels_t, positions, train_idx, args, rng, limit=args.limit_batches)
        record("head", epoch, loss)
    head_only_test, _ = evaluate(model, eeg, positions, labels, test_idx, args.eval_batch_size)

    # Phase 2: LoRA adapters + head.
    for parameter in model.lora_parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": args.lr_head_ft},
            {"params": model.lora_parameters(), "lr": args.lr_lora},
        ],
        weight_decay=args.weight_decay,
    )
    base_lrs = [group["lr"] for group in optimizer.param_groups]

    def warmup(step, n_batches):
        scale = min(1.0, (step + 1) / max(1, n_batches))
        for group, lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = lr * scale

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    best_val, best_epoch, best_state, stale = -1.0, 0, model.trainable_state(), 0
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(
            model, optimizer, eeg, labels_t, positions, train_idx, args, rng,
            warmup=warmup if epoch == 1 else None, limit=args.limit_batches,
        )
        val_acc = record("lora", epoch, loss)
        scheduler.step(val_acc)
        if val_acc > best_val:
            best_val, best_epoch, best_state, stale = val_acc, epoch, model.trainable_state(), 0
        else:
            stale += 1
            if stale >= args.patience:
                log(f"    early stop after epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state, strict=False)
    test_acc, predictions = evaluate(model, eeg, positions, labels, test_idx, args.eval_batch_size)
    low, high = bootstrap_ci(labels[test_idx], predictions, trials[test_idx], args.bootstrap, fold_seed)
    metrics = {
        "finetuned_test_bal_acc": test_acc,
        "finetuned_test_bal_acc_ci95": [low, high],
        "finetuned_predicted_right_fraction": float(predictions.mean()),
        "head_only_test_bal_acc": head_only_test,
        "best_val_bal_acc": best_val,
        "best_epoch": best_epoch,
    }
    if len(np.unique(subject_ids[test_idx])) > 1:
        metrics["finetuned_test_bal_acc_by_subject"] = {
            subject: float(balanced_accuracy_score(
                labels[test_idx][subject_ids[test_idx] == subject],
                predictions[subject_ids[test_idx] == subject],
            ))
            for subject in np.unique(subject_ids[test_idx])
        }
    del model
    torch.cuda.empty_cache()
    return metrics, history, best_state


@torch.no_grad()
def frozen_features(reve, eeg, positions, batch_size):
    """Layer-22 channel tokens averaged over time, flattened (the sweep's "channels")."""
    reve.eval()
    features = []
    for start in range(0, len(eeg), batch_size):
        batch = eeg[start:start + batch_size].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            latent = reve(batch, pos=positions.expand(batch.size(0), -1, -1))
        # float16 keeps the 1 s setup (~59k windows x 31,744 values) within GPU memory.
        features.append(latent.float().mean(dim=2).flatten(1).half())
    return torch.cat(features)


def gpu_logistic_regression(train_x, train_y, test_x, C=1.0, max_iter=500):
    """Standardize + L2 logistic regression on the GPU.

    Minimizes the same objective as scikit-learn's ``LogisticRegression(C=C)``
    after ``StandardScaler`` (divided by the sample count, which leaves the
    optimum unchanged), using full-batch L-BFGS.
    """
    mean = train_x.mean(0)
    std = train_x.std(0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x = (train_x - mean) / std
    sign = train_y.float() * 2 - 1
    weights = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    bias = torch.zeros(1, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights, bias], max_iter=max_iter, tolerance_grad=1e-6, line_search_fn="strong_wolfe"
    )
    n = len(x)

    def closure():
        optimizer.zero_grad()
        loss = F.softplus(-sign * (x @ weights + bias)).mean() + (weights @ weights) / (2 * C * n)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return (((test_x - mean) / std) @ weights + bias > 0).long().cpu().numpy()


def probe_baseline(features, labels, trials, train_idx, test_idx, args, seed):
    if isinstance(features, torch.Tensor):
        # Chunked fit: never materializes the training rows as one float32 copy.
        from Encoder.reve_frozen_loso import chunked_logistic_regression

        predictions = chunked_logistic_regression(features, labels, train_idx, test_idx)
    else:
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        probe.fit(features[train_idx], labels[train_idx])
        predictions = probe.predict(features[test_idx])
    low, high = bootstrap_ci(labels[test_idx], predictions, trials[test_idx], args.bootstrap, seed)
    return {
        "test_bal_acc": float(balanced_accuracy_score(labels[test_idx], predictions)),
        "test_bal_acc_ci95": [low, high],
        "predicted_right_fraction": float(predictions.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--output-dir", default="results/Encoder/reve_finetune_loso")
    parser.add_argument("--mode", choices=["loso", "group"], default="loso",
                        help="loso: one fold per test subject; group: hold all test subjects out together")
    parser.add_argument("--n-test-subjects", type=int, default=5)
    parser.add_argument("--test-subjects", nargs="+", default=None, help="overrides the random draw")
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--normalization", choices=NORMALIZATION_MODES, default="subject")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15, help="max LoRA epochs")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-head-ft", type=float, default=3e-4)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--head-dropout", type=float, default=0.3)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--limit-batches", type=int, default=None, help="smoke tests only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    test_subjects = args.test_subjects or sorted(
        rng.choice(ALL_SUBJECTS, size=args.n_test_subjects, replace=False).tolist(),
        key=lambda s: int(s[1:]),
    )
    folds = [[s] for s in test_subjects] if args.mode == "loso" else [test_subjects]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps({**vars(args), "test_subjects": test_subjects}, indent=1))
    log(f"test subjects: {test_subjects} | mode {args.mode} | {len(folds)} fold(s)")

    device = torch.device(args.device)
    log("loading windows for all subjects")
    eeg, labels, subject_ids, trials = load_dataset(
        args.data_root, ALL_SUBJECTS, args.window_seconds, args.normalization, args.seed, device
    )
    log(f"dataset: {tuple(eeg.shape)} on {eeg.device}")

    base_reve = AutoModel.from_pretrained("brain-bzh/reve-base", trust_remote_code=True).to(device)
    positions, _ = resolve_positions(
        AutoModel.from_pretrained("brain-bzh/reve-positions", trust_remote_code=True)
    )
    positions = positions.unsqueeze(0).to(device)

    baseline_features = None
    if not args.skip_baselines:
        log("extracting frozen REVE features and band power for baselines")
        baseline_features = {
            "frozen_probe": frozen_features(base_reve, eeg, positions, args.eval_batch_size),
            "bandpower": torch.from_numpy(np.concatenate([
                log_band_power(eeg[i:i + 512].float().cpu().numpy()).reshape(min(512, len(eeg) - i), -1)
                for i in range(0, len(eeg), 512)
            ])).to(device),
        }

    results_path = output_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for fold_number, fold_test in enumerate(folds):
        fold_name = "+".join(fold_test)
        if fold_name in results:
            log(f"skip fold {fold_name} (already done)")
            continue
        fold_seed = args.seed + fold_number
        train_subjects = [s for s in ALL_SUBJECTS if s not in fold_test]
        test_mask = np.isin(subject_ids, fold_test)
        val_mask = split_validation_trials(
            subject_ids, trials, train_subjects, args.val_fraction, np.random.default_rng(fold_seed)
        )
        train_idx = np.flatnonzero(~test_mask & ~val_mask)
        val_idx = np.flatnonzero(val_mask)
        test_idx = np.flatnonzero(test_mask)
        log(f"fold {fold_name}: train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)} windows")

        fold_result = {"test_subjects": fold_test, "train_subjects": train_subjects,
                       "windows": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))}}
        if baseline_features is not None:
            fit_idx = np.flatnonzero(~test_mask)  # baselines have no early stopping: use all training windows
            for name, features in baseline_features.items():
                fold_result[name] = probe_baseline(features, labels, trials, fit_idx, test_idx, args, fold_seed)
                log(f"  baseline {name}: {fold_result[name]['test_bal_acc']:.3f}")

        start = time.time()
        metrics, history, best_state = finetune_fold(
            base_reve, eeg, labels, trials, subject_ids, positions,
            train_idx, val_idx, test_idx, args, fold_seed,
        )
        fold_result.update(metrics)
        fold_result["history"] = history
        fold_result["minutes"] = (time.time() - start) / 60
        torch.save(best_state, output_dir / f"fold_{fold_name}_trainable_state.pt")
        log(
            f"  fold {fold_name} done in {fold_result['minutes']:.1f} min: fine-tuned "
            f"{metrics['finetuned_test_bal_acc']:.3f} {metrics['finetuned_test_bal_acc_ci95']} | "
            f"head-only {metrics['head_only_test_bal_acc']:.3f}"
        )
        results[fold_name] = fold_result
        results_path.write_text(json.dumps(results, indent=1))

    summary = {}
    for key in ["finetuned_test_bal_acc", "head_only_test_bal_acc"]:
        values = [r[key] for r in results.values()]
        summary[key] = {"mean": float(np.mean(values)), "per_fold": {k: r[key] for k, r in results.items()}}
    for name in ["frozen_probe", "bandpower"]:
        if all(name in r for r in results.values()):
            values = [r[name]["test_bal_acc"] for r in results.values()]
            summary[name] = {"mean": float(np.mean(values)),
                             "per_fold": {k: r[name]["test_bal_acc"] for k, r in results.items()}}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log("summary: " + json.dumps({k: round(v["mean"], 3) for k, v in summary.items()}))
    log("done")


if __name__ == "__main__":
    main()
