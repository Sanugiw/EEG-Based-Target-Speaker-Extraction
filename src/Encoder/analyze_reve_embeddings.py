"""Analyze REVE embeddings extracted from the AASD EEG dataset.

This script:

1. Loads labelled EEG windows from AASD MATLAB files.
2. Applies the same 128 Hz -> 200 Hz preprocessing used by the REVE runner,
   z-scoring with whole-recording statistics as in REVE pretraining.
3. Extracts REVE embeddings in batches from a chosen transformer layer.
4. Pools (or flattens) the channel/patch tokens into one vector per window.
5. Calculates class-centroid distances.
6. Tests whether a simple classifier can predict Left/Right labels.
7. Saves embeddings, a JSON summary, PCA, and t-SNE figures.

Example:
    PYTHONPATH=src python src/Encoder/analyze_reve_embeddings.py \
        --subjects S1 --max-windows 200 --device cpu

    # Paper-style linear probe: keep every token, use an intermediate layer.
    PYTHONPATH=src python src/Encoder/analyze_reve_embeddings.py \
        --window-seconds 4 --pooling flatten --layer 16

For the full dataset, omit ``--subjects`` and set ``--max-windows 0``.
"""

import argparse
import atexit
import gc
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

from Encoder.reve_preprocessing import (
    NORMALIZATION_MODES,
    SOURCE_HZ,
    TARGET_HZ,
    extract_window,
    preprocess_trials,
    seconds_to_samples,
    validate_window_seconds,
)
from transfomer_model.data_utils import load_subject_mat, subject_windows


CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ",
    "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2",
    "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4",
    "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ",
    "O2", "CB2",
]

POSITION_APPROXIMATIONS = {"CB1": "I1", "CB2": "I2"}
LABEL_NAMES = {0: "Left", 1: "Right"}
# "flatten" keeps every channel/patch token, as in the paper's unpooled linear
# probe; "channels" averages over time but keeps each channel; "attention" uses
# REVE's pretrained query-token attention pooling.
POOLING_METHODS = ("mean", "hemisphere", "channels", "flatten", "attention")
LEFT_CHANNEL_INDICES = [
    index for index, channel in enumerate(CHANNELS)
    if channel[-1:].isdigit() and int(channel[-1]) % 2 == 1
]
RIGHT_CHANNEL_INDICES = [
    index for index, channel in enumerate(CHANNELS)
    if channel[-1:].isdigit() and int(channel[-1]) % 2 == 0
]


def resolve_positions(pos_bank):
    """Resolve all channel positions and return names used for approximations."""
    available = set(pos_bank.get_all_positions())
    position_names = []
    approximations = []
    for channel in CHANNELS:
        position_name = POSITION_APPROXIMATIONS.get(channel, channel)
        if position_name not in available:
            raise ValueError(f"REVE has no position for {channel}")
        position_names.append(position_name)
        if position_name != channel:
            approximations.append(f"{channel}->{position_name}")
    return pos_bank(position_names), approximations


def collect_windows(
    data_root,
    subjects,
    window_seconds,
    stride_seconds,
    transition_buffer_seconds,
    max_windows,
    seed,
    normalization="subject",
):
    """Collect an unbiased seeded sample of windows across selected subjects."""
    window_samples = seconds_to_samples(window_seconds, SOURCE_HZ, "window_seconds")
    stride_samples = seconds_to_samples(stride_seconds, SOURCE_HZ, "stride_seconds")
    transition_buffer_samples = round(transition_buffer_seconds * SOURCE_HZ)
    candidates = []
    missing_subjects = []

    # First collect lightweight descriptors so a global limit does not favor
    # the first subject and earliest trials in filesystem order.
    for subject in subjects:
        mat_path = Path(data_root) / subject / f"{subject}.mat"
        if not mat_path.exists():
            print(f"[skip] {mat_path} not found")
            missing_subjects.append(subject)
            continue
        data, events = load_subject_mat(str(mat_path))
        if data.shape[0] != len(CHANNELS):
            raise ValueError(
                f"{mat_path} has {data.shape[0]} channels; expected {len(CHANNELS)}"
            )
        records = subject_windows(
            data,
            events,
            n_trials=data.shape[2],
            trial_len=data.shape[1],
            window_samples=window_samples,
            stride=stride_samples,
            transition_buffer_samples=transition_buffer_samples,
        )
        candidates.extend({"subject": subject, **record} for record in records)

    if not candidates:
        raise RuntimeError("No labelled windows were found")
    candidate_count = len(candidates)
    if max_windows and max_windows < candidate_count:
        rng = np.random.default_rng(seed)
        selected_indices = np.sort(
            rng.choice(candidate_count, size=max_windows, replace=False)
        )
        selected = [candidates[index] for index in selected_indices]
    else:
        selected = candidates

    # Reload only subjects represented in the selected sample, then preprocess
    # each complete trial once to avoid short-window filter boundary artifacts.
    # Subject normalization also filters unselected trials for its statistics.
    target_window_samples = round(window_samples * TARGET_HZ / SOURCE_HZ)
    eeg_shape = (len(selected), len(CHANNELS), target_window_samples)
    eeg_bytes = int(np.prod(eeg_shape)) * np.dtype(np.float32).itemsize
    temporary_eeg_path = None
    if eeg_bytes > 512 * 1024**2:
        temporary_file = tempfile.NamedTemporaryFile(
            prefix="reve_eeg_windows_", suffix=".dat", delete=False
        )
        temporary_eeg_path = temporary_file.name
        temporary_file.close()
        atexit.register(Path(temporary_eeg_path).unlink, missing_ok=True)
        windows = np.memmap(
            temporary_eeg_path, dtype=np.float32, mode="w+", shape=eeg_shape
        )
    else:
        windows = np.empty(eeg_shape, dtype=np.float32)
    window_index = 0
    labels = []
    groups = []
    metadata = []
    selected_by_subject = {
        subject: [record for record in selected if record["subject"] == subject]
        for subject in subjects
    }
    for subject in subjects:
        subject_records = selected_by_subject[subject]
        if not subject_records:
            continue
        mat_path = Path(data_root) / subject / f"{subject}.mat"
        data, _ = load_subject_mat(str(mat_path))
        selected_trials = sorted({record["trial"] for record in subject_records})
        trial_signals = preprocess_trials(data, selected_trials, normalization)
        del data
        for trial in selected_trials:
            trial_signal = trial_signals.pop(trial)
            trial_records = sorted(
                (record for record in subject_records if record["trial"] == trial),
                key=lambda record: record["start"],
            )
            for record in trial_records:
                windows[window_index] = extract_window(
                    trial_signal, record["start"], window_samples, normalization
                )
                window_index += 1
                labels.append(record["label"])
                groups.append(f"{subject}_trial_{trial}")
                metadata.append(
                    {
                        "subject": subject,
                        "trial": trial,
                        "start_sample": record["start"],
                        "end_sample": record["end"],
                        "label": record["label"],
                    }
                )

    collection = {
        "candidate_windows": candidate_count,
        "requested_subjects": list(subjects),
        "subjects": sorted({record["subject"] for record in metadata}),
        "missing_subjects": missing_subjects,
        "sampling": "all" if len(selected) == candidate_count else "uniform_without_replacement",
        "eeg_storage": "disk_memmap" if temporary_eeg_path else "memory",
        "temporary_eeg_path": temporary_eeg_path,
    }
    return (
        torch.from_numpy(windows),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups),
        metadata,
        collection,
    )


def encode(model, batch, positions, layer=-1):
    """Return REVE latents of shape ``(batch, channels, patches, dim)``.

    ``layer`` indexes the backbone outputs: 0 is the embedded input, 1..depth
    the transformer blocks, and -1 the final block.
    """
    if layer == -1:
        return model(batch, pos=positions)
    tokens = model(batch, pos=positions, return_output=True)[layer]
    # The backbone orders tokens channel-major: (batch, channels * patches, dim).
    return tokens.view(batch.size(0), batch.size(1), -1, tokens.size(-1))


def pool_latent(model, latent, pooling):
    """Reduce ``(batch, channels, patches, dim)`` latents to one vector per window."""
    if pooling == "mean":
        return latent.mean(dim=(1, 2))
    if pooling == "hemisphere":
        if latent.shape[1] != len(CHANNELS):
            raise ValueError("hemisphere pooling requires the standard 62-channel ordering")
        left = latent[:, LEFT_CHANNEL_INDICES].mean(dim=(1, 2))
        right = latent[:, RIGHT_CHANNEL_INDICES].mean(dim=(1, 2))
        return torch.cat([left, right], dim=-1)
    if pooling == "channels":
        return latent.mean(dim=2).flatten(1)
    if pooling == "flatten":
        return latent.flatten(1)
    if pooling == "attention":
        return model.attention_pooling(latent)
    raise ValueError(f"unknown pooling method: {pooling}")


def extract_embeddings(
    model,
    positions,
    eeg,
    device,
    batch_size,
    pooling="mean",
    layer=-1,
    save_channel_latents=False,
):
    """Extract pooled REVE embeddings, optionally retaining full latents."""
    all_window_embeddings = []
    all_channel_latents = [] if save_channel_latents else None
    channel_latent_shape = None
    with torch.inference_mode():
        for start in range(0, len(eeg), batch_size):
            batch = eeg[start:start + batch_size].to(device)
            batch_positions = positions.expand(batch.size(0), -1, -1)
            latent = encode(model, batch, batch_positions, layer)
            if latent.ndim != 4:
                raise ValueError(f"expected 4D REVE latents, got {tuple(latent.shape)}")
            if channel_latent_shape is None:
                channel_latent_shape = [len(eeg), *latent.shape[1:]]
            pooled = pool_latent(model, latent, pooling)

            all_window_embeddings.append(pooled.cpu())
            if all_channel_latents is not None:
                all_channel_latents.append(latent.cpu())

    window_embeddings = torch.cat(all_window_embeddings).numpy()
    channel_latents = (
        torch.cat(all_channel_latents).numpy()
        if all_channel_latents is not None else None
    )
    return channel_latents, window_embeddings, channel_latent_shape


def _mean_pairwise_distance(class_embeddings, max_pairs, rng):
    """Calculate an exact or bounded-memory estimate of mean pair distance."""
    count = len(class_embeddings)
    total_pairs = count * (count - 1) // 2
    if total_pairs == 0:
        return 0.0, 0, "exact"
    if total_pairs <= max_pairs:
        return float(pdist(class_embeddings, metric="euclidean").mean()), total_pairs, "exact"

    distance_sum = 0.0
    completed = 0
    while completed < max_pairs:
        chunk_size = min(10_000, max_pairs - completed)
        first = rng.integers(0, count, size=chunk_size)
        second = rng.integers(0, count - 1, size=chunk_size)
        second += second >= first
        distances = np.linalg.norm(
            class_embeddings[first] - class_embeddings[second], axis=1
        )
        distance_sum += float(distances.sum(dtype=np.float64))
        completed += chunk_size
    return distance_sum / max_pairs, max_pairs, "sampled"


def calculate_distances(embeddings, labels, seed=42, max_pairs=1_000_000):
    """Calculate centroid, within-class, and between-class distances."""
    result = {}
    centroids = {}
    rng = np.random.default_rng(seed)
    for label in sorted(np.unique(labels)):
        class_embeddings = embeddings[labels == label]
        centroids[str(label)] = class_embeddings.mean(axis=0)
        label_name = LABEL_NAMES.get(int(label), str(label))
        mean_distance, pair_count, mode = _mean_pairwise_distance(
            class_embeddings, max_pairs, rng
        )
        result[f"{label_name}_count"] = int(len(class_embeddings))
        result[f"{label_name}_within_euclidean_mean"] = mean_distance
        result[f"{label_name}_within_distance_pairs"] = int(pair_count)
        result[f"{label_name}_within_distance_mode"] = mode

    if "0" in centroids and "1" in centroids:
        left = centroids["0"][None, :]
        right = centroids["1"][None, :]
        result["centroid_euclidean_distance"] = float(cdist(left, right, metric="euclidean")[0, 0])
        result["centroid_cosine_distance"] = float(cdist(left, right, metric="cosine")[0, 0])
        result["centroid_l2_norm_left"] = float(np.linalg.norm(left))
        result["centroid_l2_norm_right"] = float(np.linalg.norm(right))
    return result


def train_probe(
    embeddings, labels, groups, seed, n_splits=20, group_name="subject/trial"
):
    """Evaluate a logistic probe over repeated trial-grouped splits."""
    if len(np.unique(labels)) < 2:
        return {"status": "skipped", "reason": "dataset lacks both classes"}
    if len(np.unique(groups)) < 2:
        return {"status": "skipped", "reason": "dataset has fewer than two groups"}

    splitter = GroupShuffleSplit(
        n_splits=n_splits, test_size=0.25, random_state=seed
    )
    split_results = []
    first_report = None
    for split_number, (train_idx, test_idx) in enumerate(
        splitter.split(embeddings, labels, groups), start=1
    ):
        if len(np.unique(labels[train_idx])) < 2 or len(np.unique(labels[test_idx])) < 2:
            continue
        probe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed + split_number - 1),
        )
        probe.fit(embeddings[train_idx], labels[train_idx])
        predictions = probe.predict(embeddings[test_idx])
        accuracy = float(accuracy_score(labels[test_idx], predictions))
        balanced_accuracy = float(
            balanced_accuracy_score(labels[test_idx], predictions)
        )
        split_results.append(
            {
                "split": split_number,
                "train_windows": int(len(train_idx)),
                "test_windows": int(len(test_idx)),
                "train_groups": int(len(np.unique(groups[train_idx]))),
                "test_groups": int(len(np.unique(groups[test_idx]))),
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
            }
        )
        if first_report is None:
            first_report = classification_report(
                labels[test_idx],
                predictions,
                labels=[0, 1],
                target_names=["Left", "Right"],
                output_dict=True,
                zero_division=0,
            )

    if not split_results:
        return {
            "status": "skipped",
            "reason": "no grouped split contained both classes in train and test",
        }

    accuracies = np.asarray([result["accuracy"] for result in split_results])
    balanced = np.asarray(
        [result["balanced_accuracy"] for result in split_results]
    )
    first = split_results[0]
    return {
        "status": "ok",
        "strategy": f"repeated GroupShuffleSplit by {group_name}",
        "requested_splits": n_splits,
        "completed_splits": len(split_results),
        # Retain the original fields for consumers of older summaries.
        "train_windows": first["train_windows"],
        "test_windows": first["test_windows"],
        "test_accuracy": first["accuracy"],
        "classification_report": first_report,
        "accuracy_mean": float(accuracies.mean()),
        "accuracy_std": float(accuracies.std()),
        "accuracy_min": float(accuracies.min()),
        "accuracy_max": float(accuracies.max()),
        "balanced_accuracy_mean": float(balanced.mean()),
        "balanced_accuracy_std": float(balanced.std()),
        "splits": split_results,
    }


def save_plot(points, labels, path, title):
    plt.figure(figsize=(8, 6))
    for label, name, color in [(0, "Left", "tab:blue"), (1, "Right", "tab:orange")]:
        selected = labels == label
        if selected.any():
            plt.scatter(points[selected, 0], points[selected, 1], s=18, alpha=0.7, label=name, c=color)
    plt.title(title)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--subjects", nargs="+", default=None, help="default: S1 through S18")
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=4.0,
        help="whole seconds; REVE turns each second into one temporal patch",
    )
    parser.add_argument(
        "--window-stride-seconds",
        type=float,
        default=None,
        help="default: same as --window-seconds",
    )
    parser.add_argument(
        "--transition-buffer-seconds",
        type=float,
        default=0.0,
        help="exclude this duration immediately after each attention switch",
    )
    parser.add_argument("--max-windows", type=int, default=200, help="0 means all windows")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[2] / "results" / "Encoder" / "reve_analysis"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--normalization",
        choices=NORMALIZATION_MODES,
        default="subject",
        help="z-score statistics: whole subject recording (as in REVE pretraining), trial, or window",
    )
    parser.add_argument(
        "--pooling",
        choices=POOLING_METHODS,
        default="mean",
        help=(
            "mean/hemisphere/attention give 512-1024 dims; channels gives 62*512; "
            "flatten gives 62*patches*512 and needs a lot of memory for many windows"
        ),
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="backbone output to use: 0 = embedded input, 1..depth = blocks, -1 = final",
    )
    parser.add_argument("--probe-splits", type=int, default=20)
    parser.add_argument(
        "--probe-grouping",
        choices=["trial", "subject"],
        default="trial",
        help="subject grouping evaluates generalization to unseen participants",
    )
    parser.add_argument("--max-distance-pairs", type=int, default=1_000_000)
    parser.add_argument(
        "--max-tsne-windows",
        type=int,
        default=5000,
        help="seeded t-SNE subsample limit; 0 disables the limit",
    )
    parser.add_argument(
        "--save-channel-latents",
        action="store_true",
        help="save large channel-level arrays in embeddings.npz",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="optional brain-bzh/reve-base commit or tag",
    )
    parser.add_argument(
        "--positions-revision",
        default=None,
        help="optional brain-bzh/reve-positions commit or tag",
    )
    parser.add_argument("--skip-tsne", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.max_windows < 0:
        parser.error("--max-windows must be non-negative")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.probe_splits <= 0:
        parser.error("--probe-splits must be positive")
    if args.max_distance_pairs <= 0:
        parser.error("--max-distance-pairs must be positive")
    if args.max_tsne_windows < 0:
        parser.error("--max-tsne-windows must be non-negative")
    if 0 < args.max_tsne_windows < 3:
        parser.error("--max-tsne-windows must be 0 or at least 3")
    if not np.isfinite(args.transition_buffer_seconds) or args.transition_buffer_seconds < 0:
        parser.error("--transition-buffer-seconds must be a non-negative finite number")
    stride_seconds = (
        args.window_seconds
        if args.window_stride_seconds is None else args.window_stride_seconds
    )
    try:
        patches, dropped_samples = validate_window_seconds(args.window_seconds)
        seconds_to_samples(stride_seconds, SOURCE_HZ, "window_stride_seconds")
    except ValueError as exc:
        parser.error(str(exc))

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    subjects = args.subjects or [f"S{i}" for i in range(1, 19)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")

    print(f"Loading windows from {len(subjects)} subject(s) ...")
    eeg, labels, groups, metadata, collection = collect_windows(
        args.data_root,
        subjects,
        args.window_seconds,
        stride_seconds,
        args.transition_buffer_seconds,
        args.max_windows,
        args.seed,
        args.normalization,
    )
    print(f"REVE patches per channel: {patches} (tail samples dropped: {dropped_samples})")
    print(f"Collected {len(eeg)} windows with shape {tuple(eeg.shape)}")
    print(f"Label counts: Left={(labels == 0).sum()}, Right={(labels == 1).sum()}")
    window_count = len(eeg)
    eeg_shape = list(eeg.shape)

    print("Loading REVE models ...")
    position_model_kwargs = {"trust_remote_code": True}
    if args.positions_revision:
        position_model_kwargs["revision"] = args.positions_revision
    pos_bank = AutoModel.from_pretrained(
        "brain-bzh/reve-positions", **position_model_kwargs
    )
    positions, approximations = resolve_positions(pos_bank)
    model_kwargs = {"trust_remote_code": True}
    if args.model_revision:
        model_kwargs["revision"] = args.model_revision
    model = AutoModel.from_pretrained("brain-bzh/reve-base", **model_kwargs).to(device)
    model.eval()
    depth = model.config.depth
    if not -(depth + 1) <= args.layer <= depth:
        parser.error(f"--layer must be between {-(depth + 1)} and {depth}")
    positions = positions.unsqueeze(0).to(device)

    print("Extracting embeddings ...")
    channel_latents, embeddings, channel_latent_shape = extract_embeddings(
        model,
        positions,
        eeg,
        device,
        args.batch_size,
        pooling=args.pooling,
        layer=args.layer,
        save_channel_latents=args.save_channel_latents,
    )
    del eeg
    gc.collect()
    if collection["temporary_eeg_path"]:
        Path(collection["temporary_eeg_path"]).unlink(missing_ok=True)
    distances = calculate_distances(
        embeddings, labels, args.seed, args.max_distance_pairs
    )
    probe_groups = groups
    probe_group_name = "subject/trial"
    if args.probe_grouping == "subject":
        probe_groups = np.asarray([record["subject"] for record in metadata])
        probe_group_name = "subject"
    probe = train_probe(
        embeddings,
        labels,
        probe_groups,
        args.seed,
        n_splits=args.probe_splits,
        group_name=probe_group_name,
    )

    pca_status = "skipped: fewer than two windows or embedding dimensions"
    pca_points = np.empty((len(embeddings), 0), dtype=np.float32)
    pca_explained_variance = []
    if min(embeddings.shape) >= 2:
        pca = PCA(n_components=2, random_state=args.seed)
        pca_points = pca.fit_transform(embeddings)
        pca_explained_variance = pca.explained_variance_ratio_.tolist()
        save_plot(pca_points, labels, output_dir / "pca.png", "REVE embeddings: PCA")
        pca_status = "ok"

    tsne_status = "skipped"
    tsne_points = np.empty((0, 2), dtype=np.float32)
    tsne_indices = np.empty(0, dtype=np.int64)
    if not args.skip_tsne and len(embeddings) >= 3:
        tsne_indices = np.arange(len(embeddings))
        if args.max_tsne_windows and len(tsne_indices) > args.max_tsne_windows:
            rng = np.random.default_rng(args.seed)
            tsne_indices = np.sort(
                rng.choice(
                    len(embeddings), size=args.max_tsne_windows, replace=False
                )
            )
        perplexity = min(30, len(tsne_indices) - 1)
        tsne_points = TSNE(
            n_components=2, perplexity=perplexity, random_state=args.seed,
            init="pca", learning_rate="auto",
        ).fit_transform(embeddings[tsne_indices])
        save_plot(
            tsne_points,
            labels[tsne_indices],
            output_dir / "tsne.png",
            "REVE embeddings: t-SNE",
        )
        tsne_status = "ok" if len(tsne_indices) == len(embeddings) else "ok (subsampled)"

    saved_arrays = {
        "window_embeddings": embeddings,
        "labels": labels,
        "groups": groups,
        "pca": pca_points,
        "tsne": tsne_points,
        "tsne_indices": tsne_indices,
    }
    if channel_latents is not None:
        saved_arrays["channel_latents"] = channel_latents
    np.savez_compressed(output_dir / "embeddings.npz", **saved_arrays)
    summary = {
        "requested_subjects": collection["requested_subjects"],
        "subjects": collection["subjects"],
        "missing_subjects": collection["missing_subjects"],
        "candidate_windows": collection["candidate_windows"],
        "sampling": collection["sampling"],
        "eeg_storage": collection["eeg_storage"],
        "seed": args.seed,
        "window_seconds": args.window_seconds,
        "window_stride_seconds": stride_seconds,
        "transition_buffer_seconds": args.transition_buffer_seconds,
        "normalization": args.normalization,
        "reve_patches_per_channel": patches,
        "reve_dropped_tail_samples": dropped_samples,
        "pooling": args.pooling,
        "layer": args.layer,
        "probe_grouping": args.probe_grouping,
        "model_revision": getattr(model.config, "_commit_hash", None) or args.model_revision,
        "positions_revision": (
            getattr(pos_bank.config, "_commit_hash", None) or args.positions_revision
        ),
        "windows": window_count,
        "eeg_shape": eeg_shape,
        "window_embedding_shape": list(embeddings.shape),
        "channel_latent_shape": channel_latent_shape,
        "channel_latents_saved": channel_latents is not None,
        "position_approximations": approximations,
        "distances": distances,
        "probe": probe,
        "pca": {
            "status": pca_status,
            "explained_variance_ratio": pca_explained_variance,
        },
        "tsne": {
            "status": tsne_status,
            "windows": int(len(tsne_indices)),
        },
        "metadata": metadata,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Window embeddings: {embeddings.shape}")
    print(f"Centroid distances: {json.dumps(distances, indent=2)}")
    print(f"Probe: {json.dumps(probe, indent=2)}")
    print(f"Saved analysis to {output_dir}/")


if __name__ == "__main__":
    main()
