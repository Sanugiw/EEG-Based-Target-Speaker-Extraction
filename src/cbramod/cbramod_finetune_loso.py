"""Leave-one-subject-out fine-tuning of CBraMod for AASD Left/Right attention.

CBraMod counterpart of ``src/Encoder/reve_finetune_loso.py``. Folds, windows,
validation trials, baselines and bootstrap CIs come from the same code with
the same seed, so results are directly comparable with the REVE runs. The
backbone is small (~4M parameters), so it is fully fine-tuned as in the
CBraMod paper rather than adapted with LoRA:

1. head-only phase: backbone frozen, classification head trained;
2. full fine-tuning: backbone and head with separate learning rates (AdamW,
   one warmup epoch then per-step cosine decay, label smoothing), with Mixup
   and early stopping on held-out trials of the training subjects.

Input is in units of 100 uV, as in CBraMod pretraining (``--scaling uv100``);
``--scaling subject`` uses the REVE scripts' z-score instead (ablation).

Baselines evaluated on the same folds:
* ``frozen_probe``: logistic regression on frozen CBraMod features (final
  layer, patch features averaged over time per channel: 62 x 200 dims);
* ``bandpower``: logistic regression on log band power.

Example (run inside tmux):
    PYTHONPATH=src python src/cbramod/cbramod_finetune_loso.py --n-test-subjects 5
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
from sklearn.metrics import balanced_accuracy_score

from cbramod.cbramod_data import SCALING_MODES, load_dataset, log
from cbramod.cbramod_model import D_MODEL, WEIGHTS_REVISION, load_cbramod
from Encoder.band_power import log_band_power
from Encoder.reve_cross_subject import bootstrap_ci
from Encoder.reve_finetune_loso import ALL_SUBJECTS, probe_baseline, split_validation_trials


HEADS = ("channels", "avgpool", "all_patch_reps")


class CBraModClassifier(nn.Module):
    """CBraMod backbone plus a classification head on its patch features.

    ``channels`` averages each channel's patch features over time, then
    LayerNorm -> linear (the head of the REVE scripts). ``avgpool`` and
    ``all_patch_reps`` are the CBraMod repository's ``avgpooling_patch_reps``
    and ``all_patch_reps`` heads.
    """

    def __init__(self, backbone, n_channels, n_patches, head, dropout):
        super().__init__()
        self.backbone = backbone
        self.head_type = head
        if head == "channels":
            self.head = nn.Sequential(
                nn.LayerNorm(D_MODEL), nn.Flatten(1), nn.Dropout(dropout), nn.Linear(n_channels * D_MODEL, 2)
            )
        elif head == "avgpool":
            self.head = nn.Linear(D_MODEL, 2)
        elif head == "all_patch_reps":
            self.head = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(n_channels * n_patches * D_MODEL, n_patches * D_MODEL), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(n_patches * D_MODEL, D_MODEL), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(D_MODEL, 2),
            )
        else:
            raise ValueError(f"unknown head: {head}")

    def forward(self, eeg):
        features = self.backbone(eeg)  # (batch, channels, patches, D_MODEL)
        if self.head_type == "channels":
            features = features.mean(dim=2)
        elif self.head_type == "avgpool":
            features = features.mean(dim=(1, 2))
        return self.head(features)


@torch.no_grad()
def predict(model, eeg, indices, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(indices), batch_size):
        batch = eeg[indices[start:start + batch_size]].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            logits = model(batch)
        predictions.append(logits.argmax(1).cpu())
    return torch.cat(predictions).numpy()


def evaluate(model, eeg, labels, indices, batch_size):
    predictions = predict(model, eeg, indices, batch_size)
    return float(balanced_accuracy_score(labels[indices], predictions)), predictions


def run_epoch(model, optimizer, eeg, labels_t, indices, args, rng, scheduler=None, limit=None):
    """One training epoch with Mixup; ``scheduler`` is stepped per batch. Returns the mean loss."""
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
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            logits = model(batch)
        logits = logits.float()
        loss = lam * F.cross_entropy(logits, target, label_smoothing=args.label_smoothing)
        if lam < 1.0:
            loss = loss + (1 - lam) * F.cross_entropy(logits, target_b, label_smoothing=args.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.grad_clip
        )
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def state_copy(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def finetune_fold(base_backbone, eeg, labels, trials, subject_ids, train_idx, val_idx, test_idx, args, fold_seed):
    """Two-phase fine-tuning; returns metrics, the history, and the best state."""
    torch.manual_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)
    model = CBraModClassifier(
        copy.deepcopy(base_backbone), eeg.shape[1], eeg.shape[2], args.head, args.head_dropout
    ).to(eeg.device)
    labels_t = torch.from_numpy(labels).to(eeg.device)
    history = []

    def record(phase, epoch, loss):
        val_acc, _ = evaluate(model, eeg, labels, val_idx, args.eval_batch_size)
        test_acc, _ = evaluate(model, eeg, labels, test_idx, args.eval_batch_size)
        history.append({"phase": phase, "epoch": epoch, "train_loss": loss,
                        "val_bal_acc": val_acc, "test_bal_acc_monitor_only": test_acc})
        log(f"    {phase} epoch {epoch}: loss {loss:.4f} | val {val_acc:.3f} | test(monitor) {test_acc:.3f}")
        return val_acc

    # Phase 1: backbone frozen, head only.
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    for epoch in range(1, args.epochs_head + 1):
        loss = run_epoch(model, optimizer, eeg, labels_t, train_idx, args, rng, limit=args.limit_batches)
        record("head", epoch, loss)
    head_only_test, _ = evaluate(model, eeg, labels, test_idx, args.eval_batch_size)

    # Phase 2: whole model, separate learning rates for backbone and head.
    for parameter in model.backbone.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": args.lr_head_ft},
            {"params": model.backbone.parameters(), "lr": args.lr_backbone},
        ],
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = len(train_idx) // args.batch_size
    if args.limit_batches is not None:
        steps_per_epoch = min(steps_per_epoch, args.limit_batches)
    total_steps = steps_per_epoch * args.epochs

    def lr_scale(step):
        warmup = min(1.0, (step + 1) / max(1, steps_per_epoch))
        cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total_steps))))
        return warmup * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    best_val, best_epoch, best_state, stale = -1.0, 0, state_copy(model), 0
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(
            model, optimizer, eeg, labels_t, train_idx, args, rng, scheduler=scheduler, limit=args.limit_batches
        )
        val_acc = record("full", epoch, loss)
        if val_acc > best_val:
            best_val, best_epoch, best_state, stale = val_acc, epoch, state_copy(model), 0
        else:
            stale += 1
            if stale >= args.patience:
                log(f"    early stop after epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    test_acc, predictions = evaluate(model, eeg, labels, test_idx, args.eval_batch_size)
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
def frozen_features(backbone, eeg, batch_size):
    """Final-layer patch features averaged over time, flattened per window (62 x 200)."""
    backbone.eval()
    features = []
    for start in range(0, len(eeg), batch_size):
        batch = eeg[start:start + batch_size].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            latent = backbone(batch)
        features.append(latent.float().mean(dim=2).flatten(1).half())
    return torch.cat(features)


def band_power_features(eeg, chunk=512):
    """Log band power of every window, flattened to ``(windows, channels * bands)``."""
    blocks = []
    for start in range(0, len(eeg), chunk):
        block = eeg[start:start + chunk].float().flatten(2).cpu().numpy()  # (n, channels, time)
        blocks.append(log_band_power(block).reshape(len(block), -1))
    return torch.from_numpy(np.concatenate(blocks)).to(eeg.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--output-dir", default="results/cbramod/finetune_loso")
    parser.add_argument("--mode", choices=["loso", "group"], default="loso",
                        help="loso: one fold per test subject; group: hold all test subjects out together")
    parser.add_argument("--n-test-subjects", type=int, default=5)
    parser.add_argument("--test-subjects", nargs="+", default=None, help="overrides the random draw")
    parser.add_argument("--window-seconds", type=float, default=4.0, help="whole seconds (1 s per patch)")
    parser.add_argument("--scaling", choices=SCALING_MODES, default="uv100")
    parser.add_argument("--head", choices=HEADS, default="channels")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30, help="max full fine-tuning epochs (cosine length)")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-head-ft", type=float, default=5e-4, help="CBraMod repo: 1e-3 * sqrt(batch / 256)")
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01, help="cosine floor, relative to each lr")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--limit-batches", type=int, default=None, help="smoke tests only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Same draw as reve_finetune_loso.py for the same seed and --n-test-subjects.
    rng = np.random.default_rng(args.seed)
    test_subjects = args.test_subjects or sorted(
        rng.choice(ALL_SUBJECTS, size=args.n_test_subjects, replace=False).tolist(),
        key=lambda s: int(s[1:]),
    )
    folds = [[s] for s in test_subjects] if args.mode == "loso" else [test_subjects]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(
        {**vars(args), "test_subjects": test_subjects, "weights_revision": WEIGHTS_REVISION}, indent=1
    ))
    log(f"test subjects: {test_subjects} | mode {args.mode} | {len(folds)} fold(s)")

    device = torch.device(args.device)
    log(f"loading windows for all subjects (scaling {args.scaling})")
    eeg, labels, subject_ids, trials = load_dataset(
        args.data_root, ALL_SUBJECTS, args.window_seconds, args.scaling, device
    )
    log(f"dataset: {tuple(eeg.shape)} on {eeg.device}")

    base_backbone = load_cbramod(device)
    log(f"CBraMod: {sum(p.numel() for p in base_backbone.parameters()) / 1e6:.2f}M parameters")

    baseline_features = None
    if not args.skip_baselines:
        log("extracting frozen CBraMod features and band power for baselines")
        baseline_features = {
            "frozen_probe": frozen_features(base_backbone, eeg, args.eval_batch_size),
            "bandpower": band_power_features(eeg),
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
            base_backbone, eeg, labels, trials, subject_ids,
            train_idx, val_idx, test_idx, args, fold_seed,
        )
        fold_result.update(metrics)
        fold_result["history"] = history
        fold_result["minutes"] = (time.time() - start) / 60
        torch.save({k: v.cpu() for k, v in best_state.items()}, output_dir / f"fold_{fold_name}_state.pt")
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
