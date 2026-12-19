"""Compare random EEG crops and participant/side-balanced training on the existing stimulus folds."""

import argparse
import json
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.Encoder_NODE.config import CACHE_DIR, CHANNELS, TRIAL_SAMPLES
from src.direction_aad import train
from src.direction_aad.benchmark import collect_out_of_fold, concatenate_windows, take, write_json
from src.direction_aad.data import WINDOW, load_eeg_mat, load_raw_windows, scale_windows


VARIANTS = (("random_crops", True, False), ("balanced", False, True), ("both", True, True))
MODELS = ("baseline", *(name for name, _, _ in VARIANTS))
BATCH_SIZE = 128


def sampling_groups(subjects, labels):
    groups = defaultdict(list)
    for i, (subject, label) in enumerate(zip(subjects, labels)):
        groups[subject, label].append(i)
    return [np.asarray(groups[key]) for key in sorted(groups)]


def balanced_quotas(n, groups, rng):
    count, extra = divmod(n, len(groups))
    quota = np.full(len(groups), count)
    quota[rng.permutation(len(groups))[:extra]] += 1
    return quota


def balanced_grid_batches(eeg, labels, groups, rng):
    rows = []
    for ids, size in zip(groups, balanced_quotas(len(eeg), groups, rng)):
        drawn = rng.choice(ids, min(size, len(ids)), replace=False)
        if size > len(ids):
            drawn = np.concatenate((drawn, rng.choice(ids, size - len(ids))))
        rows.append(drawn)
    order = torch.from_numpy(rng.permutation(np.concatenate(rows))).to(eeg.device)
    for batch in order.split(BATCH_SIZE):
        yield eeg[batch].float(), labels[batch]


def load_trials(listens, device):
    """Store trial EEG as (trial, sample, channel) for batched index-based crops."""
    by_subject = defaultdict(list)
    for listen in listens:
        by_subject[listen["subject"]].append(listen["trial"])
    trial_keys = [(subject, trial) for subject, trials in by_subject.items() for trial in trials]
    index = {key: i for i, key in enumerate(trial_keys)}
    if len(index) != len(trial_keys):
        raise ValueError("Expected unique participant/trial pairs")
    signals = torch.empty((len(index), TRIAL_SAMPLES, len(CHANNELS)), dtype=torch.float32, device=device)
    offset = 0
    for subject, trials in by_subject.items():
        eeg = load_eeg_mat(subject)
        signals[offset:offset + len(trials)].copy_(torch.from_numpy(eeg.transpose(2, 1, 0)[trials]))
        offset += len(trials)
    return signals, index


class RandomCrops:
    def __init__(self, signals, trial_index, train_listens, scale):
        segments, subjects = [], []
        for listen in train_listens:
            for start, end, side in listen["segments"]:
                admissible_starts = end - start - WINDOW + 1
                if admissible_starts > 0:
                    trial = trial_index[listen["subject"], listen["trial"]]
                    segments.append((trial, start, side, admissible_starts))
                    subjects.append(listen["subject"])
        self.segments = np.asarray(segments)
        self.groups = sampling_groups(subjects, self.segments[:, 2])
        self.signals = signals
        self.scale = torch.as_tensor(scale, device=signals.device)[None, :, None]

    def coordinates(self, n, balanced, rng):
        groups = self.groups if balanced else [np.arange(len(self.segments))]
        samples = []
        for ids, size in zip(groups, balanced_quotas(n, groups, rng)):
            segments = self.segments[ids]
            ends = np.cumsum(segments[:, 3])
            position = rng.integers(ends[-1], size=size)
            segment = np.searchsorted(ends, position, side="right")
            start = segments[segment, 1] + position - (ends[segment] - segments[segment, 3])
            samples.append(np.column_stack((segments[segment, 0], start, segments[segment, 2])))
        return rng.permutation(np.concatenate(samples))

    def batches(self, n, balanced, rng):
        coordinates = torch.from_numpy(self.coordinates(n, balanced, rng)).to(self.signals.device)
        for rows in coordinates.split(BATCH_SIZE):
            trial, start, side = rows.unbind(dim=1)
            yield crop_eeg(self.signals, trial, start, self.scale), side.float()


def crop_eeg(signals, trials, starts, scale, samples=WINDOW):
    ticks = torch.arange(samples, device=signals.device)
    eeg = signals[trials[:, None], starts[:, None] + ticks].transpose(1, 2).contiguous()
    centered = (eeg - eeg.mean(dim=-1, keepdim=True)).half().float()
    # Match the fixed-grid path's half-precision storage after demeaning and scaling.
    return (centered / scale).clamp(-8, 8).half().float()


def run_fold(windows, signals, trial_index, listens, fold, previous, output, settings, device):
    rows = {split: np.flatnonzero(np.isin(windows.mixtures, mixtures)) for split, mixtures in fold.items()}
    baseline = json.loads((previous / "two_scale.json").read_text())
    np.testing.assert_array_equal(rows["test"], baseline["test_rows"])
    by_split = {split: take(windows, indices) for split, indices in rows.items()}
    scaled, scale, _ = scale_windows(by_split)
    np.testing.assert_array_equal(scale, np.load(previous / "channel_scales.npy"))
    tensors = {split: torch.from_numpy(eeg).to(device) for split, eeg in scaled.items()}
    training = by_split["train"]
    train_mixtures = set(fold["train"])
    crops = RandomCrops(signals, trial_index, [r for r in listens if r["mix_file"] in train_mixtures], scale)
    groups = sampling_groups(training.subjects, training.labels)
    if len(groups) != len(crops.groups):
        raise ValueError("Fixed and random crop sampling must cover the same participant/side groups")
    labels = torch.from_numpy(training.labels).float().to(device)
    args = SimpleNamespace(seed=settings["seed"], out=output, epochs=settings["pool_epochs"],
                           patience=settings["patience"], batch_size=BATCH_SIZE)
    results = dict(baseline=baseline)
    print(f"{output.name} | {len(training.labels)} training windows per epoch, {len(rows['test'])} test windows",
          flush=True)
    for name, random_crops, balanced in VARIANTS:
        record = output / f"{name}.json"
        if record.exists():
            results[name] = json.loads(record.read_text())
            continue
        rng = np.random.default_rng(args.seed)
        if random_crops:
            batches = partial(crops.batches, len(training.labels), balanced, rng)
        else:
            batches = partial(balanced_grid_batches, tensors["train"], labels, groups, rng)
        model, fit = train.train_model(name, "pool", "global", True, tensors, by_split, args, device,
                                       training_batches=batches)
        pred = train.predict(model, tensors["test"], BATCH_SIZE)
        metrics = train.summarize_predictions(pred, by_split["test"])
        result = dict(fit=fit, test=metrics, test_rows=rows["test"].tolist(), predictions=pred.astype(int).tolist())
        write_json(record, result)
        results[name] = result
        print(f"{output.name} {name} TEST | mean participant {metrics['mean_subject_accuracy']:.2%} | "
              f"balanced {metrics['overall']['balanced_accuracy']:.2%}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    source = json.loads((args.benchmark / "manifest.json").read_text())
    prior = json.loads((args.benchmark / "summary.json").read_text())
    folds, settings = source["folds"], source["settings"]
    if prior["completed_folds"] != len(folds) or settings["max_windows"] is not None:
        parser.error("The source benchmark must contain complete folds and full windows")
    manifest = dict(benchmark=str(args.benchmark.resolve()), device=args.device, source=source, models=list(MODELS))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error("Output directory already contains a run with different settings")
    write_json(path, manifest)

    start = time.monotonic()
    print(f"Loading fixed-grid and continuous trial EEG on {device}", flush=True)
    raw, _ = load_raw_windows()
    windows = concatenate_windows(raw.values())
    del raw
    listens = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, trial_index = load_trials(listens, device)
    results = []
    for i, fold in enumerate(folds, start=1):
        name = f"fold_{i:02d}"
        folder = args.out / name
        folder.mkdir(exist_ok=True)
        results.append(run_fold(windows, signals, trial_index, listens, fold, args.benchmark / name, folder,
                                settings, device))
        summary, n_test = collect_out_of_fold(windows, results, MODELS, paired_baseline="baseline")
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=len(folds), n_test=n_test,
                   window_seconds=source["window_seconds"], models=summary, elapsed_seconds=time.monotonic() - start))
    if n_test != len(windows.labels):
        raise ValueError("Expected exactly one held-out prediction per window")
    print(f"Finished {len(folds)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
