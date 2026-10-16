"""Sweep REVE linear probes over window length, normalization, layer, and pooling.

For each window length and normalization the subject's windows are encoded
once, features for every (layer, pooling) pair are pooled from that single
forward pass, and each is scored with a trial-grouped logistic-regression
probe. A log band-power probe on the same windows is included as a baseline,
plus a shuffled-label control for the best 4 s / subject configuration.

Results are appended to ``results.json`` in the output directory; stages
already present there are skipped, so an interrupted run can be resumed.

Example:
    PYTHONPATH=src python src/Encoder/reve_probe_sweep.py --subject S1
"""

import os

# Probe fits run in parallel workers; keep each one from oversubscribing BLAS.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from transformers import AutoModel

from Encoder.analyze_reve_embeddings import (
    collect_windows,
    pool_latent,
    resolve_positions,
    train_probe,
)
from Encoder.band_power import log_band_power


# window_s, normalizations, poolings. "flatten" equals "channels" at 1 s.
STAGES = [
    (4, ["subject", "trial", "window"], ["mean", "hemisphere", "channels", "flatten", "attention"]),
    (1, ["window", "subject"], ["mean", "hemisphere", "channels", "attention"]),
]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def layer_features(model, positions, eeg, layers, poolings, device, batch_size):
    """Pooled features for every (layer, pooling) pair from one forward pass."""
    features = {(layer, pooling): [] for layer in layers for pooling in poolings}
    with torch.inference_mode():
        for start in range(0, len(eeg), batch_size):
            batch = eeg[start:start + batch_size].to(device)
            outputs = model(
                batch, pos=positions.expand(batch.size(0), -1, -1), return_output=True
            )
            for layer in layers:
                tokens = outputs[layer]
                latent = tokens.view(batch.size(0), batch.size(1), -1, tokens.size(-1))
                for pooling in poolings:
                    features[(layer, pooling)].append(
                        pool_latent(model, latent, pooling).float().cpu()
                    )
    return {key: torch.cat(value).numpy() for key, value in features.items()}


def spill_to_disk(features, feature_dir):
    """Save features as .npy and return read-only memmaps shared by probe workers."""
    paths = {}
    for (layer, pooling), values in features.items():
        path = Path(feature_dir) / f"L{layer}_{pooling}.npy"
        np.save(path, values)
        paths[(layer, pooling)] = path
    features.clear()
    return {key: np.load(path, mmap_mode="r") for key, path in paths.items()}


def probe(name, embeddings, labels, groups, seed, n_splits, **metadata):
    result = train_probe(
        embeddings, labels, groups, seed, n_splits=n_splits, group_name="trial"
    )
    return {
        "name": name,
        **metadata,
        "dims": int(embeddings.shape[1]),
        "bal_acc_mean": result.get("balanced_accuracy_mean"),
        "bal_acc_std": result.get("balanced_accuracy_std"),
        "acc_mean": result.get("accuracy_mean"),
        "splits": result.get("completed_splits"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--subject", default="S1")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="default: results/Encoder/reve_<subject>_comparison",
    )
    parser.add_argument(
        "--feature-dir",
        default=None,
        help="where per-stage features are spilled; default: a temporary directory",
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16, 20, 22])
    parser.add_argument("--splits", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=3, help="parallel probe workers")
    parser.add_argument("--shuffled-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    output_dir = Path(args.output_dir or f"results/Encoder/reve_{args.subject.lower()}_comparison")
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

    with tempfile.TemporaryDirectory(prefix="reve_sweep_features_") as temporary_dir:
        feature_dir = Path(args.feature_dir or temporary_dir)
        feature_dir.mkdir(parents=True, exist_ok=True)
        for window_s, normalizations, poolings in STAGES:
            for normalization in normalizations:
                if (window_s, normalization) in done_stages:
                    log(f"skip {window_s}s / {normalization} (already in results)")
                    continue
                log(f"collect {window_s}s / {normalization}")
                eeg, labels, groups, _, _ = collect_windows(
                    args.data_root, [args.subject], window_s, window_s, 0.0, 0,
                    args.seed, normalization,
                )
                log(f"  {len(eeg)} windows, encoding")
                features = spill_to_disk(
                    layer_features(
                        model, positions, eeg, args.layers, poolings, device,
                        batch_size=32 if window_s > 1 else 128,
                    ),
                    feature_dir,
                )
                common = {"seed": args.seed, "n_splits": args.splits}
                jobs = [
                    delayed(probe)(
                        "reve", values, labels, groups, window_s=window_s,
                        normalization=normalization, layer=layer, pooling=pooling, **common,
                    )
                    for (layer, pooling), values in features.items()
                ]
                jobs.append(
                    delayed(probe)(
                        "bandpower", log_band_power(eeg).reshape(len(eeg), -1), labels, groups,
                        window_s=window_s, normalization=normalization, layer=None,
                        pooling="logpower", **common,
                    )
                )
                log(f"  probing {len(jobs)} configs")
                results = Parallel(n_jobs=args.jobs)(jobs)
                rows.extend(results)
                best = max(
                    (row for row in results if row["name"] == "reve"),
                    key=lambda row: row["bal_acc_mean"],
                )
                log(f"  best: L{best['layer']} {best['pooling']} {best['bal_acc_mean']:.3f}")
                results_path.write_text(json.dumps(rows, indent=1))

                if window_s == 4 and normalization == "subject" and args.shuffled_repeats:
                    key = (best["layer"], best["pooling"])
                    rng = np.random.default_rng(args.seed)
                    shuffled = Parallel(n_jobs=args.jobs)(
                        delayed(probe)(
                            "shuffled", features[key], rng.permutation(labels), groups,
                            window_s=window_s, normalization=normalization,
                            layer=key[0], pooling=key[1], **common,
                        )
                        for _ in range(args.shuffled_repeats)
                    )
                    rows.extend(shuffled)
                    log(
                        "  shuffled-label control: "
                        + ", ".join(f"{row['bal_acc_mean']:.3f}" for row in shuffled)
                    )
                del features, eeg
                results_path.write_text(json.dumps(rows, indent=1))
    log("done")


if __name__ == "__main__":
    main()
