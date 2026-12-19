"""Fit participant-specific output adjustments to the frozen two-scale decoder."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from src.direction_aad.benchmark import collect_out_of_fold, concatenate_windows, take, write_json
from src.direction_aad.data import load_raw_windows, scale_windows
from src.direction_aad.train import DirectionDecoder, metrics, summarize_predictions


HEADS = ("shared", "bias", "linear")
PENALTIES = (0.01, 0.1, 1.0, 10.0)


@torch.inference_mode()
def frozen_features(model, eeg, device):
    features, logits = [], []
    hidden_head = model.head[:-1]
    for batch in torch.from_numpy(eeg).split(128):
        hidden = hidden_head(model.encode(batch.to(device).float()))
        features.append(hidden.cpu().numpy())
        logits.append(model.head[-1](hidden).squeeze(-1).cpu().numpy())
    return np.concatenate(features).astype(np.float64), np.concatenate(logits).astype(np.float64)


def fit_adjustment(features, logits, labels, penalty):
    """Learn a penalized adjustment to the shared logit with equal weight per class."""
    counts = np.bincount(labels, minlength=2)
    if (counts == 0).any():
        return np.zeros(features.shape[1])
    weights = 0.5 / counts[labels]

    def objective(coef):
        score = logits + features @ coef
        loss = weights @ (np.logaddexp(0, score) - labels * score) + 0.5 * penalty * (coef @ coef)
        gradient = features.T @ (weights * (expit(score) - labels)) + penalty * coef
        return loss, gradient

    result = minimize(objective, np.zeros(features.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 250})
    if not result.success:
        raise RuntimeError(f"Participant head optimization failed: {result.message}")
    return result.x


def fit_heads(features, logits, windows):
    training, validation = windows["train"], windows["val"]
    subjects = np.unique(training.subjects)
    feature_scale = features["train"].std(axis=0).clip(min=0.01)
    centers = {subject: features["train"][training.subjects == subject].mean(axis=0) for subject in subjects}
    history, selected = {}, {}
    for head in ("bias", "linear"):
        inputs = {}
        for split in ("train", "val"):
            for subject in subjects:
                mask = windows[split].subjects == subject
                centered = (features[split][mask] - centers[subject]) / feature_scale
                inputs[split, subject] = design_matrix(centered, head)

        history[head] = []
        best = -1
        for penalty in PENALTIES:
            candidates = {}
            val_logits = logits["val"].copy()
            for subject in subjects:
                train_mask, val_mask = training.subjects == subject, validation.subjects == subject
                coef = fit_adjustment(inputs["train", subject], logits["train"][train_mask],
                                      training.labels[train_mask], penalty)
                candidates[subject] = coef
                val_logits[val_mask] += inputs["val", subject] @ coef
            val = metrics(val_logits >= 0, validation.labels)
            history[head].append(dict(penalty=penalty, val=val))
            if val["balanced_accuracy"] >= best:
                best = val["balanced_accuracy"]
                selected[head] = dict(penalty=penalty, coefficients=candidates)
    return selected, history, centers, feature_scale


def design_matrix(centered, head):
    bias = np.ones((len(centered), 1))
    return bias if head == "bias" else np.concatenate((bias, centered), axis=1)


def run_fold(windows, fold, checkpoint_dir, output_dir, device):
    rows = {split: np.flatnonzero(np.isin(windows.mixtures, mixtures)) for split, mixtures in fold.items()}
    by_split = {split: take(windows, indices) for split, indices in rows.items()}
    scaled, scale, _ = scale_windows(by_split)
    np.testing.assert_array_equal(scale, np.load(checkpoint_dir / "channel_scales.npy"))
    checkpoint = torch.load(checkpoint_dir / "two_scale.pt", map_location="cpu", weights_only=True)
    model = DirectionDecoder(checkpoint["readout"], checkpoint["two_scale"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])

    features, logits = {}, {}
    for split in ("train", "val"):
        features[split], logits[split] = frozen_features(model, scaled[split], device)
    selected, history, centers, feature_scale = fit_heads(features, logits, by_split)
    fitted = {head: dict(penalty=item["penalty"], coefficients={s: coef.tolist()
                  for s, coef in item["coefficients"].items()}) for head, item in selected.items()}
    write_json(output_dir / "heads.json", dict(selected=fitted, validation=history,
               shared_validation=metrics(logits["val"] >= 0, by_split["val"].labels),
               centers={s: v.tolist() for s, v in centers.items()}, feature_scale=feature_scale.tolist()))

    # Only the fixed heads see the outer test data.
    test_features, test_logits = frozen_features(model, scaled["test"], device)
    test = by_split["test"]
    predictions = {"shared": test_logits >= 0}
    for head, item in selected.items():
        score = test_logits.copy()
        for subject, coef in item["coefficients"].items():
            mask = test.subjects == subject
            centered = (test_features[mask] - centers[subject]) / feature_scale
            score[mask] += design_matrix(centered, head) @ coef
        predictions[head] = score >= 0

    previous = json.loads((checkpoint_dir / "two_scale.json").read_text())
    np.testing.assert_array_equal(previous["test_rows"], rows["test"])
    disagreements = int(np.count_nonzero(predictions["shared"] != previous["predictions"]))
    results = {}
    for head, pred in predictions.items():
        report = summarize_predictions(pred, test)
        results[head] = dict(test=report, test_rows=rows["test"].tolist(), predictions=pred.astype(int).tolist())
        print(f"{output_dir.name} {head} | mean participant {report['mean_subject_accuracy']:.2%} | "
              f"balanced {report['overall']['balanced_accuracy']:.2%}", flush=True)
    write_json(output_dir / "results.json", dict(models=results, shared_disagreements=disagreements))
    return results, disagreements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    manifest = json.loads((args.benchmark / "manifest.json").read_text())
    prior = json.loads((args.benchmark / "summary.json").read_text())
    folds = manifest["folds"]
    if prior["completed_folds"] != len(folds) or manifest["settings"]["max_windows"] is not None:
        parser.error("The source benchmark must contain complete folds and full windows")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    print(f"Loading the original benchmark windows on {device}", flush=True)
    raw, _ = load_raw_windows()
    windows = concatenate_windows(raw.values())
    del raw
    results, disagreements = [], []
    with threadpool_limits(limits=4):
        for i, fold in enumerate(folds, start=1):
            name = f"fold_{i:02d}"
            folder = args.out / name
            folder.mkdir()
            record, n_different = run_fold(windows, fold, args.benchmark / name, folder, device)
            results.append(record)
            disagreements.append(n_different)
        summary, n_test = collect_out_of_fold(windows, results, HEADS, paired_baseline="shared")
    if n_test != len(windows.labels):
        raise ValueError("Expected exactly one held-out prediction per window")
    write_json(args.out / "summary.json", dict(benchmark=str(args.benchmark), device=args.device,
               window_seconds=manifest["window_seconds"], folds=len(folds), n_test=n_test,
               shared_disagreements=disagreements, models=summary, elapsed_seconds=time.monotonic() - start))
    print(f"Finished {len(folds)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
