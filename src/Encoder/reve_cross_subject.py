"""Cross-subject REVE linear probes: train on one subject, test on another.

Uses the same grid as ``reve_probe_sweep.py`` (window length x normalization
x layer x pooling, plus a log band-power baseline). For every configuration a
standardized logistic-regression probe is fit on all windows of the training
subject and evaluated on all windows of the test subject, in both directions.
Confidence intervals come from bootstrapping the test subject's trials, and a
shuffled-label control is run for the best 4 s / subject configuration.

Results are appended to ``results.json``; finished stages are skipped.

Example:
    PYTHONPATH=src python src/Encoder/reve_cross_subject.py --train-subject S1 --test-subject S2
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

from Encoder.analyze_reve_embeddings import collect_windows, resolve_positions
from Encoder.band_power import log_band_power
from Encoder.reve_probe_sweep import STAGES, layer_features, log, spill_to_disk


def bootstrap_ci(labels, predictions, trials, n_boot, seed):
    """95% CI of balanced accuracy, resampling whole test trials with replacement."""
    rng = np.random.default_rng(seed)
    unique_trials = np.unique(trials)
    indices_by_trial = {trial: np.flatnonzero(trials == trial) for trial in unique_trials}
    scores = []
    for _ in range(n_boot):
        sample = rng.choice(unique_trials, size=len(unique_trials), replace=True)
        indices = np.concatenate([indices_by_trial[trial] for trial in sample])
        if len(np.unique(labels[indices])) == 2:
            scores.append(balanced_accuracy_score(labels[indices], predictions[indices]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def cross_probe(name, train, test, seed, n_boot, **metadata):
    """Fit on all training-subject windows and score on all test-subject windows."""
    train_x, train_y = train
    test_x, test_y, test_trials = test
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    probe.fit(train_x, train_y)
    predictions = probe.predict(test_x)
    low, high = bootstrap_ci(test_y, predictions, test_trials, n_boot, seed)
    return {
        "name": name,
        **metadata,
        "dims": int(train_x.shape[1]),
        "train_windows": int(len(train_y)),
        "test_windows": int(len(test_y)),
        "bal_acc": float(balanced_accuracy_score(test_y, predictions)),
        "bal_acc_ci95": [low, high],
        "acc": float(accuracy_score(test_y, predictions)),
        "predicted_right_fraction": float(predictions.mean()),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--train-subject", default="S1")
    parser.add_argument("--test-subject", default="S2")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="default: results/Encoder/reve_cross_<train>_<test>",
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16, 20, 22])
    parser.add_argument("--jobs", type=int, default=3, help="parallel probe workers")
    parser.add_argument("--bootstrap", type=int, default=1000, help="trial bootstrap resamples")
    parser.add_argument("--shuffled-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    subjects = [args.train_subject, args.test_subject]
    if subjects[0] == subjects[1]:
        parser.error("--train-subject and --test-subject must differ")
    output_dir = Path(
        args.output_dir
        or f"results/Encoder/reve_cross_{subjects[0].lower()}_{subjects[1].lower()}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model = AutoModel.from_pretrained("brain-bzh/reve-base", trust_remote_code=True).to(device).eval()
    depth = model.config.depth
    if any(not 0 <= layer <= depth for layer in args.layers):
        parser.error(f"--layers must be between 0 and {depth}")
    positions, _ = resolve_positions(
        AutoModel.from_pretrained("brain-bzh/reve-positions", trust_remote_code=True)
    )
    positions = positions.unsqueeze(0).to(device)

    results_path = output_dir / "results.json"
    rows = json.loads(results_path.read_text()) if results_path.exists() else []
    done_stages = {(row["window_s"], row["normalization"]) for row in rows if row["name"] == "reve"}
    directions = [(subjects[0], subjects[1]), (subjects[1], subjects[0])]

    with tempfile.TemporaryDirectory(prefix="reve_cross_features_") as feature_root:
        for window_s, normalizations, poolings in STAGES:
            for normalization in normalizations:
                if (window_s, normalization) in done_stages:
                    log(f"skip {window_s}s / {normalization} (already in results)")
                    continue
                data = {}
                for subject in subjects:
                    eeg, labels, _, metadata, _ = collect_windows(
                        args.data_root, [subject], window_s, window_s, 0.0, 0,
                        args.seed, normalization,
                    )
                    trials = np.array([record["trial"] for record in metadata])
                    log(f"{window_s}s / {normalization} / {subject}: {len(eeg)} windows, encoding")
                    feature_dir = Path(feature_root) / subject
                    feature_dir.mkdir(exist_ok=True)
                    features = spill_to_disk(
                        layer_features(
                            model, positions, eeg, args.layers, poolings, device,
                            batch_size=32 if window_s > 1 else 128,
                        ),
                        feature_dir,
                    )
                    features[(None, "logpower")] = log_band_power(eeg).reshape(len(eeg), -1)
                    data[subject] = (features, labels, trials)
                    del eeg

                common = {
                    "seed": args.seed, "n_boot": args.bootstrap,
                    "window_s": window_s, "normalization": normalization,
                }
                jobs = []
                for train_subject, test_subject in directions:
                    train_features, train_y, _ = data[train_subject]
                    test_features, test_y, test_trials = data[test_subject]
                    for (layer, pooling), train_x in train_features.items():
                        jobs.append(delayed(cross_probe)(
                            "bandpower" if layer is None else "reve",
                            (train_x, train_y),
                            (test_features[(layer, pooling)], test_y, test_trials),
                            train_subject=train_subject, test_subject=test_subject,
                            layer=layer, pooling=pooling, **common,
                        ))
                log(f"  probing {len(jobs)} configs")
                results = Parallel(n_jobs=args.jobs)(jobs)
                rows.extend(results)
                for train_subject, test_subject in directions:
                    best = max(
                        (row for row in results if row["name"] == "reve"
                         and row["train_subject"] == train_subject),
                        key=lambda row: row["bal_acc"],
                    )
                    band = next(
                        row for row in results if row["name"] == "bandpower"
                        and row["train_subject"] == train_subject
                    )
                    log(
                        f"  {train_subject}->{test_subject} best: L{best['layer']} {best['pooling']} "
                        f"{best['bal_acc']:.3f} | bandpower {band['bal_acc']:.3f}"
                    )
                results_path.write_text(json.dumps(rows, indent=1))

                if window_s == 4 and normalization == "subject" and args.shuffled_repeats:
                    train_subject, test_subject = directions[0]
                    best = max(
                        (row for row in results if row["name"] == "reve"
                         and row["train_subject"] == train_subject),
                        key=lambda row: row["bal_acc"],
                    )
                    key = (best["layer"], best["pooling"])
                    train_features, train_y, _ = data[train_subject]
                    test_features, test_y, test_trials = data[test_subject]
                    rng = np.random.default_rng(args.seed)
                    shuffled = Parallel(n_jobs=args.jobs)(
                        delayed(cross_probe)(
                            "shuffled",
                            (train_features[key], rng.permutation(train_y)),
                            (test_features[key], test_y, test_trials),
                            train_subject=train_subject, test_subject=test_subject,
                            layer=key[0], pooling=key[1], **common,
                        )
                        for _ in range(args.shuffled_repeats)
                    )
                    rows.extend(shuffled)
                    log(
                        "  shuffled-label control: "
                        + ", ".join(f"{row['bal_acc']:.3f}" for row in shuffled)
                    )
                del data
                results_path.write_text(json.dumps(rows, indent=1))
    log("done")


if __name__ == "__main__":
    main()
