"""Leave-one-subject-out training of LateralGAT for AASD Left/Right attention.

Same folds, windows, validation trials, band-power baseline and bootstrap CIs
as the REVE and CBraMod scripts (their helpers are reused with the same
seed), here with 2 s windows and all 18 subjects held out in turn by default.
The model is trained from scratch for each fold: AdamW, one warmup epoch then
per-step cosine decay, Mixup, and early stopping on held-out trials of the
training subjects. Mirror augmentation swaps the hemispheres (P7 <-> P8, ...)
of a random half of each batch and flips their labels.

Each fold reports two test scores:
* ``test_bal_acc``: the model's predictions as they are;
* ``centered_test_bal_acc``: after subtracting the median Right-minus-Left
  score over the test subject's windows, i.e. predicting Right for half of
  them. This uses only the test subject's unlabelled outputs and removes a
  subject-level bias; the classes are roughly balanced in every recording.

Example (run inside tmux or with nohup):
    PYTHONPATH=src python src/lateral_gat/train_loso.py --output-dir results/lateral_gat/full_2s
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")  # training and baselines run on the GPU

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from Encoder.band_power import log_band_power
from Encoder.reve_cross_subject import bootstrap_ci
from Encoder.reve_finetune_loso import ALL_SUBJECTS, probe_baseline, split_validation_trials
from lateral_gat.data import ALIGNMENTS, SOURCE_HZ, load_dataset, log
from lateral_gat.model import READOUTS, LateralGAT
from lateral_gat.montage import mirror_permutation


@torch.no_grad()
def right_minus_left(model, eeg, indices, batch_size):
    """Right-minus-Left score z of each window (Right is predicted when z > 0)."""
    model.eval()
    scores = []
    for start in range(0, len(indices), batch_size):
        logits = model(eeg[indices[start:start + batch_size]].float())
        scores.append((logits[:, 1] - logits[:, 0]).cpu())
    return torch.cat(scores).numpy()


def centered(scores, subject_ids):
    """Scores minus each subject's median score."""
    scores = scores.copy()
    for subject in np.unique(subject_ids):
        mask = subject_ids == subject
        scores[mask] -= np.median(scores[mask])
    return scores


def evaluate(model, eeg, labels, indices, batch_size):
    scores = right_minus_left(model, eeg, indices, batch_size)
    return float(balanced_accuracy_score(labels[indices], scores > 0)), scores


def run_epoch(model, optimizer, scheduler, eeg, labels_t, indices, perm, args, rng):
    """One training epoch with mirror augmentation and Mixup; returns the mean loss."""
    model.train()
    order = rng.permutation(indices)
    losses = []
    n_batches = len(order) // args.batch_size
    if args.limit_batches is not None:
        n_batches = min(n_batches, args.limit_batches)
    for step in range(n_batches):
        batch_idx = order[step * args.batch_size:(step + 1) * args.batch_size]
        batch = eeg[batch_idx].float()
        target = labels_t[batch_idx]
        if args.mirror_prob > 0:
            flip = torch.from_numpy(rng.random(len(batch_idx)) < args.mirror_prob).to(batch.device)
            batch = torch.where(flip[:, None, None], batch[:, perm], batch)
            target = torch.where(flip, 1 - target, target)
        lam = 1.0
        if args.mixup_alpha > 0:
            lam = float(rng.beta(args.mixup_alpha, args.mixup_alpha))
            permutation = torch.from_numpy(rng.permutation(len(batch_idx))).to(batch.device)
            batch = lam * batch + (1 - lam) * batch[permutation]
            target_b = target[permutation]
        logits = model(batch)
        loss = lam * F.cross_entropy(logits, target, label_smoothing=args.label_smoothing)
        if lam < 1.0:
            loss = loss + (1 - lam) * F.cross_entropy(logits, target_b, label_smoothing=args.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def state_copy(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def train_fold(eeg, labels, trials, subject_ids, train_idx, val_idx, test_idx, args, fold_seed):
    """Train from scratch; returns metrics, the history, and the best state."""
    torch.manual_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)
    model = LateralGAT(
        eeg.shape[2], dim=args.dim, heads=args.heads, layers=args.layers,
        k_neighbours=args.knn if args.graph == "knn" else 0, readout=args.readout,
        dropout=args.dropout, drop_edge=args.drop_edge,
    ).to(eeg.device)
    labels_t = torch.from_numpy(labels).to(eeg.device)
    perm = torch.from_numpy(mirror_permutation()).to(eeg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_idx) // args.batch_size
    if args.limit_batches is not None:
        steps_per_epoch = min(steps_per_epoch, args.limit_batches)
    total_steps = steps_per_epoch * args.epochs

    def lr_scale(step):
        warmup = min(1.0, (step + 1) / max(1, steps_per_epoch))
        cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total_steps))))
        return warmup * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    history = []
    best_val, best_epoch, best_state, stale = -1.0, 0, state_copy(model), 0
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(model, optimizer, scheduler, eeg, labels_t, train_idx, perm, args, rng)
        val_acc, _ = evaluate(model, eeg, labels, val_idx, args.eval_batch_size)
        test_acc, _ = evaluate(model, eeg, labels, test_idx, args.eval_batch_size)
        history.append({"epoch": epoch, "train_loss": loss, "val_bal_acc": val_acc,
                        "test_bal_acc_monitor_only": test_acc})
        log(f"    epoch {epoch}: loss {loss:.4f} | val {val_acc:.3f} | test(monitor) {test_acc:.3f}")
        if val_acc > best_val:
            best_val, best_epoch, best_state, stale = val_acc, epoch, state_copy(model), 0
        else:
            stale += 1
            if stale >= args.patience:
                log(f"    early stop after epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    test_acc, scores = evaluate(model, eeg, labels, test_idx, args.eval_batch_size)
    predictions = (scores > 0).astype(np.int64)
    centered_predictions = (centered(scores, subject_ids[test_idx]) > 0).astype(np.int64)
    test_labels, test_trials = labels[test_idx], trials[test_idx]
    metrics = {
        "test_bal_acc": test_acc,
        "test_bal_acc_ci95": list(bootstrap_ci(test_labels, predictions, test_trials, args.bootstrap, fold_seed)),
        "predicted_right_fraction": float(predictions.mean()),
        "centered_test_bal_acc": float(balanced_accuracy_score(test_labels, centered_predictions)),
        "centered_test_bal_acc_ci95": list(
            bootstrap_ci(test_labels, centered_predictions, test_trials, args.bootstrap, fold_seed)
        ),
        "best_val_bal_acc": best_val,
        "best_epoch": best_epoch,
    }
    del model
    torch.cuda.empty_cache()
    return metrics, history, best_state


def band_power_features(eeg, chunk=1024):
    """Log band power of every window, flattened to ``(windows, channels * bands)``."""
    blocks = []
    for start in range(0, len(eeg), chunk):
        block = eeg[start:start + chunk].float().cpu().numpy()
        blocks.append(log_band_power(block, sampling_hz=SOURCE_HZ).reshape(len(block), -1))
    return torch.from_numpy(np.concatenate(blocks)).to(eeg.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--output-dir", default="results/lateral_gat/full_2s")
    parser.add_argument("--test-subjects", nargs="+", default=ALL_SUBJECTS, help="one LOSO fold each")
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--alignment", choices=ALIGNMENTS, default="ea")
    parser.add_argument("--ea-shrinkage", type=float, default=0.1)
    parser.add_argument("--graph", choices=["knn", "none"], default="knn", help="none: self-loops only")
    parser.add_argument("--knn", type=int, default=6)
    parser.add_argument("--readout", choices=READOUTS, default="antisymmetric")
    parser.add_argument("--mirror-prob", type=float, default=0.5, help="0 disables mirror augmentation")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--drop-edge", type=float, default=0.1)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=40, help="max epochs (cosine length)")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01, help="cosine floor, relative to --lr")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--limit-batches", type=int, default=None, help="smoke tests only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=1))
    log(f"test subjects: {args.test_subjects} | {len(args.test_subjects)} fold(s)")

    device = torch.device(args.device)
    log(f"loading {args.window_seconds:g} s windows for all subjects (alignment {args.alignment})")
    eeg, labels, subject_ids, trials = load_dataset(
        args.data_root, ALL_SUBJECTS, args.window_seconds, args.alignment, args.ea_shrinkage, device
    )
    log(f"dataset: {tuple(eeg.shape)} on {eeg.device}")
    bandpower = None if args.skip_baselines else band_power_features(eeg)

    results_path = output_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for fold_number, test_subject in enumerate(args.test_subjects):
        if test_subject in results:
            log(f"skip fold {test_subject} (already done)")
            continue
        fold_seed = args.seed + fold_number
        train_subjects = [s for s in ALL_SUBJECTS if s != test_subject]
        test_mask = subject_ids == test_subject
        val_mask = split_validation_trials(
            subject_ids, trials, train_subjects, args.val_fraction, np.random.default_rng(fold_seed)
        )
        train_idx = np.flatnonzero(~test_mask & ~val_mask)
        val_idx = np.flatnonzero(val_mask)
        test_idx = np.flatnonzero(test_mask)
        log(f"fold {test_subject}: train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)} windows")

        fold_result = {"test_subject": test_subject,
                       "windows": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))}}
        if bandpower is not None:
            fit_idx = np.flatnonzero(~test_mask)  # no early stopping: use all training windows
            fold_result["bandpower"] = probe_baseline(bandpower, labels, trials, fit_idx, test_idx, args, fold_seed)
            log(f"  baseline bandpower: {fold_result['bandpower']['test_bal_acc']:.3f}")

        start = time.time()
        metrics, history, best_state = train_fold(
            eeg, labels, trials, subject_ids, train_idx, val_idx, test_idx, args, fold_seed
        )
        fold_result.update(metrics)
        fold_result["history"] = history
        fold_result["minutes"] = (time.time() - start) / 60
        torch.save({k: v.cpu() for k, v in best_state.items()}, output_dir / f"fold_{test_subject}_state.pt")
        log(
            f"  fold {test_subject} done in {fold_result['minutes']:.1f} min: "
            f"{metrics['test_bal_acc']:.3f} {[round(v, 3) for v in metrics['test_bal_acc_ci95']]} | "
            f"centered {metrics['centered_test_bal_acc']:.3f} | Right predicted {metrics['predicted_right_fraction']:.2f}"
        )
        results[test_subject] = fold_result
        results_path.write_text(json.dumps(results, indent=1))

    summary = {}
    for key in ["test_bal_acc", "centered_test_bal_acc"]:
        summary[key] = {"mean": float(np.mean([r[key] for r in results.values()])),
                        "per_fold": {k: r[key] for k, r in results.items()}}
    if all("bandpower" in r for r in results.values()):
        summary["bandpower"] = {"mean": float(np.mean([r["bandpower"]["test_bal_acc"] for r in results.values()])),
                                "per_fold": {k: r["bandpower"]["test_bal_acc"] for k, r in results.items()}}
    summary["below_chance"] = sorted(
        (k for k, r in results.items() if r["test_bal_acc_ci95"][1] < 0.5), key=lambda s: int(s[1:])
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log("summary: " + json.dumps({k: round(v["mean"], 3) for k, v in summary.items() if isinstance(v, dict)})
        + f" | CI entirely below chance: {summary['below_chance']}")
    log("done")


if __name__ == "__main__":
    main()
