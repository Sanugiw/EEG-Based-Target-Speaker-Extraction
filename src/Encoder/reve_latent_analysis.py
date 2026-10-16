"""Investigate Left/Right separation in REVE's latent space versus band power.

For each setup (best 4 s and 1 s probe configurations from the sweep) this
script extracts per-channel REVE features and log band-power features from
the same windows, then reports:

* trial-grouped linear probe accuracy, also after removing each trial's mean;
* k-NN accuracy using neighbours from other trials only;
* centroid distance / within-class spread, silhouette, and the share of
  variance explained by attention vs. trial, each with shuffled baselines;
* per-channel probe accuracy, drawn as a head map;
* PCA and t-SNE plots coloured by label, trial, and time in trial.

Metrics are merged into ``latent_metrics.json`` so setups can be rerun alone.

Example:
    PYTHONPATH=src python src/Encoder/reve_latent_analysis.py --subject S1 --setups 4s 1s
"""

import os

# Per-channel probes run in many parallel workers; single-threaded BLAS keeps
# them from oversubscribing the CPU.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, pairwise_distances, silhouette_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

from Encoder.analyze_reve_embeddings import (
    CHANNELS,
    LEFT_CHANNEL_INDICES,
    RIGHT_CHANNEL_INDICES,
    collect_windows,
    encode,
    resolve_positions,
)
from Encoder.band_power import log_band_power
from Encoder.reve_preprocessing import SOURCE_HZ


SETUPS = {
    "4s": {"window_s": 4, "normalization": "trial", "layer": 22},
    "1s": {"window_s": 1, "normalization": "subject", "layer": 16},
}
N_PERMUTATIONS = 20
N_PCS = 50
KNN_NEIGHBOURS = 15


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def reve_channel_features(model, positions, eeg, layer, device, batch_size):
    """Return ``(windows, channels, dim)`` REVE tokens averaged over time patches."""
    features = []
    with torch.inference_mode():
        for start in range(0, len(eeg), batch_size):
            batch = eeg[start:start + batch_size].to(device)
            latent = encode(model, batch, positions.expand(batch.size(0), -1, -1), layer)
            features.append(latent.mean(dim=2).float().cpu())
    return torch.cat(features).numpy()


def grouped_score(make_model, X, y, splits):
    scores = []
    for train_idx, test_idx in splits:
        classifier = make_model().fit(X[train_idx], y[train_idx])
        scores.append(balanced_accuracy_score(y[test_idx], classifier.predict(X[test_idx])))
    return float(np.mean(scores)), float(np.std(scores))


def linear_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def knn_probe(seed):
    return lambda: make_pipeline(
        StandardScaler(), PCA(N_PCS, random_state=seed), KNeighborsClassifier(KNN_NEIGHBOURS)
    )


def eta_squared(Z, groups):
    """Fraction of standardized feature variance explained by group means, averaged over features."""
    grand_mean = Z.mean(0)
    total = ((Z - grand_mean) ** 2).sum(0)
    between = np.zeros(Z.shape[1])
    for group in np.unique(groups):
        mask = groups == group
        between += mask.sum() * (Z[mask].mean(0) - grand_mean) ** 2
    return float(np.mean(between / np.maximum(total, 1e-12)))


def centroid_ratio(Z, y):
    """Distance between class centroids divided by mean distance to own centroid."""
    left, right = Z[y == 0].mean(0), Z[y == 1].mean(0)
    spread = np.concatenate(
        [np.linalg.norm(Z[y == 0] - left, axis=1), np.linalg.norm(Z[y == 1] - right, axis=1)]
    ).mean()
    return float(np.linalg.norm(left - right) / spread)


def geometry(X, y, trials, splits, seed):
    """Separation metrics for one feature space; returns PCA points and metrics."""
    rng = np.random.default_rng(seed)
    Z = StandardScaler().fit_transform(X)
    pca = PCA(N_PCS, random_state=seed).fit(Z)
    points = pca.transform(Z)
    distances = pairwise_distances(points)
    permutations = [rng.permutation(y) for _ in range(N_PERMUTATIONS)]
    trial_centered = Z.copy()
    for trial in np.unique(trials):
        trial_centered[trials == trial] -= trial_centered[trials == trial].mean(0)
    n_windows, n_trials = len(y), len(np.unique(trials))
    metrics = {
        "linear_probe_bal_acc": grouped_score(linear_probe, X, y, splits),
        "linear_probe_trial_centered_bal_acc": grouped_score(linear_probe, trial_centered, y, splits),
        "knn_bal_acc_other_trials_only": grouped_score(knn_probe(seed), X, y, splits),
        "centroid_ratio": centroid_ratio(Z, y),
        "centroid_ratio_shuffled_mean": float(np.mean([centroid_ratio(Z, p) for p in permutations])),
        "silhouette_label_pca50": float(silhouette_score(distances, y, metric="precomputed")),
        "silhouette_label_shuffled_mean": float(
            np.mean([silhouette_score(distances, p, metric="precomputed") for p in permutations])
        ),
        "silhouette_trial_pca50": float(silhouette_score(distances, trials, metric="precomputed")),
        "eta2_label": eta_squared(Z, y),
        "eta2_label_shuffled_mean": float(np.mean([eta_squared(Z, p) for p in permutations[:5]])),
        "eta2_trial": eta_squared(Z, trials),
        "eta2_trial_chance": (n_trials - 1) / (n_windows - 1),
        "pca50_explained_variance": float(pca.explained_variance_ratio_.sum()),
    }
    return points, metrics


def per_channel_accuracy(features, y, splits, jobs):
    """Balanced accuracy of a linear probe on each channel's features alone."""
    results = Parallel(n_jobs=jobs)(
        delayed(grouped_score)(linear_probe, features[:, channel], y, splits)
        for channel in range(features.shape[1])
    )
    return np.array([mean for mean, _ in results])


def scatter_panels(points, y, trials, seconds, title, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    panels = [
        (y, "label (0=Left, 1=Right)", "coolwarm"),
        (trials, "trial", "tab20"),
        (seconds, "time in trial (s)", "viridis"),
    ]
    for ax, (values, name, cmap) in zip(axes, panels):
        scatter = ax.scatter(points[:, 0], points[:, 1], c=values, cmap=cmap, s=8, alpha=0.75)
        ax.set_title(f"coloured by {name}")
        fig.colorbar(scatter, ax=ax)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def head_maps(xy, accuracy_by_space, title, path):
    vmax = max(0.55, max(acc.max() for acc in accuracy_by_space.values()))
    fig, axes = plt.subplots(1, len(accuracy_by_space), figsize=(7 * len(accuracy_by_space), 6.5))
    for ax, (name, accuracy) in zip(np.atleast_1d(axes), accuracy_by_space.items()):
        scatter = ax.scatter(
            xy[:, 0], xy[:, 1], c=accuracy, cmap="magma", vmin=0.5, vmax=vmax, s=420, edgecolors="k"
        )
        for (x, y), channel, acc in zip(xy, CHANNELS, accuracy):
            ax.text(
                x, y, f"{channel}\n{acc:.2f}", ha="center", va="center", fontsize=5.5,
                color="white" if acc < (0.5 + vmax) / 2 else "black",
            )
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{name}: per-channel probe (nose up, left = left)")
        fig.colorbar(scatter, ax=ax, shrink=0.7, label="balanced accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--subject", default="S1")
    parser.add_argument(
        "--output-dir", default=None, help="default: results/Encoder/reve_<subject>_latent"
    )
    parser.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS))
    parser.add_argument("--splits", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=12, help="parallel per-channel probe workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    output_dir = Path(args.output_dir or f"results/Encoder/reve_{args.subject.lower()}_latent")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model = AutoModel.from_pretrained("brain-bzh/reve-base", trust_remote_code=True).to(device).eval()
    positions, _ = resolve_positions(
        AutoModel.from_pretrained("brain-bzh/reve-positions", trust_remote_code=True)
    )
    xy = positions[:, :2].numpy()
    positions = positions.unsqueeze(0).to(device)

    metrics_path = output_dir / "latent_metrics.json"
    summary = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for setup_name in args.setups:
        setup = {"name": setup_name, **SETUPS[setup_name]}
        setup_dir = output_dir / setup_name
        setup_dir.mkdir(parents=True, exist_ok=True)
        log(f"{setup}")
        eeg, y, _, metadata, _ = collect_windows(
            args.data_root, [args.subject], setup["window_s"], setup["window_s"], 0.0, 0,
            args.seed, setup["normalization"],
        )
        trials = np.array([record["trial"] for record in metadata])
        seconds = np.array([record["start_sample"] / SOURCE_HZ for record in metadata])
        splits = list(
            GroupShuffleSplit(args.splits, test_size=0.25, random_state=args.seed).split(
                np.zeros(len(y)), groups=trials
            )
        )
        spaces = {
            "REVE": reve_channel_features(
                model, positions, eeg, setup["layer"], device,
                batch_size=32 if setup["window_s"] > 1 else 128,
            ),
            "Band power": log_band_power(eeg),
        }
        del eeg

        summary[setup_name] = {"setup": setup, "windows": int(len(y))}
        channel_accuracy = {}
        for name, features in spaces.items():
            log(f"  {name}: features {features.shape}")
            points, metrics = geometry(
                features.reshape(len(features), -1), y, trials, splits, args.seed
            )
            tag = name.lower().replace(" ", "_")
            label = f"{args.subject} {setup_name} {name}"
            scatter_panels(
                points[:, :2], y, trials, seconds, f"{label}: PCA (first 2 PCs)",
                setup_dir / f"pca_{tag}.png",
            )
            tsne = TSNE(
                2, perplexity=30, init="pca", learning_rate="auto", random_state=args.seed
            ).fit_transform(points)
            scatter_panels(tsne, y, trials, seconds, f"{label}: t-SNE", setup_dir / f"tsne_{tag}.png")

            accuracy = per_channel_accuracy(features, y, splits, args.jobs)
            channel_accuracy[name] = accuracy
            order = np.argsort(-accuracy)
            metrics["per_channel"] = {
                "top10": [(CHANNELS[i], round(float(accuracy[i]), 3)) for i in order[:10]],
                "mean": float(accuracy.mean()),
                "left_hemisphere_mean": float(accuracy[LEFT_CHANNEL_INDICES].mean()),
                "right_hemisphere_mean": float(accuracy[RIGHT_CHANNEL_INDICES].mean()),
                "all": {channel: round(float(acc), 4) for channel, acc in zip(CHANNELS, accuracy)},
            }
            summary[setup_name][name] = metrics
            log("  " + json.dumps({k: v for k, v in metrics.items() if k != "per_channel"}))
            log(f"  top channels: {metrics['per_channel']['top10']}")
            metrics_path.write_text(json.dumps(summary, indent=1))
        head_maps(
            xy, channel_accuracy,
            f"{args.subject} {setup_name}: which channels separate Left/Right",
            setup_dir / "channel_headmap.png",
        )
    log("done")


if __name__ == "__main__":
    main()
