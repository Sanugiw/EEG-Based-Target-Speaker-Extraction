"""Test longer-context distillation and one-second forecasting for two-second direction decoding."""

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.Encoder_NODE.config import CACHE_DIR, TRIAL_SAMPLES
from src.direction_aad import train
from src.direction_aad.benchmark import collect_out_of_fold, concatenate_windows, take, write_json
from src.direction_aad.data import LEFT, WINDOW, load_raw_windows, scale_windows, windows_for_listen
from src.direction_aad.sampling_experiment import BATCH_SIZE, RandomCrops, crop_eeg, load_trials


HISTORY = 3
TEMPERATURE = 2.0
DISTILL_WEIGHT = 0.35
FORECAST_WEIGHT = 0.1
VARIANTS = (("forecast", False, True), ("distill", True, False), ("both", True, True))
MODELS = ("baseline", *(name for name, _, _ in VARIANTS))


class HistoryTeacher(nn.Module):
    """Add a recurrent history correction to the saved two-second classifier."""

    def __init__(self, shared_head):
        super().__init__()
        self.shared_head = deepcopy(shared_head).requires_grad_(False)
        self.gru = nn.GRU(train.WIDTH, train.WIDTH, batch_first=True)
        self.correction = nn.Linear(train.WIDTH, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, features):
        _, last = self.gru(features)
        return (self.shared_head(features[:, -1]) + self.correction(last[0])).squeeze(-1)


class ForecastStudent(train.DirectionDecoder):
    def __init__(self):
        super().__init__("pool", two_scale=True)
        with torch.random.fork_rng(devices=[]):
            self.forecast_head = nn.Linear(train.WIDTH, len(LEFT) * len(train.BANDS))

    def forecast(self, prefix):
        return self.forecast_head(self.encode_waveform(prefix))


def training_loss(model, hard_loss, logit, flip, keep, mirror, teacher_logit, prefix, suffix):
    loss = hard_loss
    if teacher_logit is not None:
        target = torch.where(flip, -teacher_logit, teacher_logit)
        soft = F.binary_cross_entropy_with_logits(logit / TEMPERATURE, (target / TEMPERATURE).sigmoid())
        loss = (1 - DISTILL_WEIGHT) * hard_loss + DISTILL_WEIGHT * TEMPERATURE ** 2 * soft
    if prefix is not None:
        prefix = torch.where(flip[:, None, None], prefix[:, mirror], prefix) * keep
        power = train.log_power(suffix, model.half_taper, model.half_bands)
        target = (power[:, model.left] - power[:, model.right]).flatten(1).clamp(-4, 4) / 4
        target = torch.where(flip[:, None], -target, target)
        loss = loss + FORECAST_WEIGHT * F.smooth_l1_loss(model.forecast(prefix), target)
    return loss


def grid_coordinates(listens, trial_index):
    legacy = {split: [] for split in ("train", "val", "test")}
    for listen in listens:
        trial = trial_index[listen["subject"], listen["trial"]]
        legacy[listen["split"]].extend((trial, offset, label) for offset, label, _ in windows_for_listen(listen))
    return np.concatenate([np.asarray(rows) for rows in legacy.values()])


@torch.no_grad()
def encode_grid(encoder, signals, scale):
    """Encode all regular two-second blocks for chronological history lookup."""
    width = TRIAL_SAMPLES // WINDOW
    ids = torch.arange(len(signals) * width, device=signals.device)
    projection = encoder.head[:-1]
    features = []
    for rows in ids.split(256):
        x = crop_eeg(signals, rows // width, (rows % width) * WINDOW, scale)
        features.append(projection(encoder.encode(x)))
    return torch.cat(features).reshape(len(signals), width, -1)


def contexts(grid, coordinates, current=None):
    trials, starts, _ = coordinates.unbind(dim=1)
    grid_position = starts // WINDOW
    past = grid_position[:, None] - torch.arange(HISTORY, 0, -1, device=grid.device)
    previous = grid[trials[:, None], past.clamp_min(0)]
    previous = previous.masked_fill(past[..., None] < 0, 0)
    if current is None:
        current = grid[trials, grid_position]
    return torch.cat((previous, current[:, None]), dim=1)


def teacher_scores(teacher, features):
    teacher.eval()
    with torch.no_grad():
        return torch.cat([teacher(x) for x in features.split(256)])


def fit_teacher(encoder, grid, coords, windows, seed, path):
    torch.manual_seed(seed)
    teacher = HistoryTeacher(encoder.head[-1]).to(grid.device)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=1e-3, weight_decay=1e-3)
    rng = torch.Generator(device=grid.device).manual_seed(seed)
    features = {split: contexts(grid, coords[split]) for split in ("train", "val")}
    labels = torch.from_numpy(windows["train"].labels).float().to(grid.device)
    history, best, best_epoch = [], -1, 0
    if path.exists() and path.with_suffix(".json").exists():
        teacher.load_state_dict(torch.load(path, map_location=grid.device, weights_only=True))
        return teacher.eval(), json.loads(path.with_suffix(".json").read_text())
    for epoch in range(1, 31):
        teacher.train()
        for batch in torch.randperm(len(labels), generator=rng, device=grid.device).split(BATCH_SIZE):
            loss = F.binary_cross_entropy_with_logits(teacher(features["train"][batch]), labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        pred = teacher_scores(teacher, features["val"]).cpu().numpy() >= 0
        val = train.summarize_predictions(pred, windows["val"])
        score = val["overall"]["balanced_accuracy"]
        history.append(dict(epoch=epoch, val=val["overall"]))
        if score > best:
            best, best_epoch = score, epoch
            best_validation = val
            torch.save(teacher.state_dict(), path)
        if epoch - best_epoch >= 8:
            break
    teacher.load_state_dict(torch.load(path, map_location=grid.device, weights_only=True))
    data = dict(best_epoch=best_epoch, validation=best_validation, history=history,
                test=train.summarize_predictions(teacher_scores(teacher, contexts(grid, coords["test"]))
                                                 .cpu().numpy() >= 0, windows["test"]))
    write_json(path.with_suffix(".json"), data)
    return teacher.eval(), data


class TrialBatches:
    """Use identical crop draws across arms and cache teacher targets in GPU memory."""

    def __init__(self, crops, grid, encoder, teacher, n, seed):
        self.crops, self.grid, self.teacher = crops, grid, teacher
        self.projection, self.encoder = encoder.head[:-1], encoder
        self.n, self.seed = n, seed
        self.targets = {}

    @torch.no_grad()
    def distill_targets(self, rows):
        scores = []
        for batch in rows.split(256):
            trials, starts, _ = batch.unbind(dim=1)
            eeg = crop_eeg(self.crops.signals, trials, starts, self.crops.scale)
            current = self.projection(self.encoder.encode(eeg))
            scores.append(self.teacher(contexts(self.grid, batch, current)))
        return torch.cat(scores)

    def sampler(self, distill, forecast):
        rng = np.random.default_rng(self.seed)
        epoch = 0

        def batches():
            nonlocal epoch
            rows = torch.from_numpy(self.crops.coordinates(self.n, True, rng)).to(self.grid.device)
            if distill and epoch not in self.targets:
                self.targets[epoch] = self.distill_targets(rows)
            for start in range(0, len(rows), BATCH_SIZE):
                group = slice(start, start + BATCH_SIZE)
                trial, offset, side = rows[group].unbind(dim=1)
                eeg = crop_eeg(self.crops.signals, trial, offset, self.crops.scale)
                soft = self.targets[epoch][group] if distill else None
                prefix = suffix = None
                if forecast:
                    half = WINDOW // 2
                    # Center each half independently so prefix preprocessing uses no suffix samples.
                    prefix = crop_eeg(self.crops.signals, trial, offset, self.crops.scale, half)
                    suffix = crop_eeg(self.crops.signals, trial, offset + half, self.crops.scale, half)
                yield eeg, side.float(), soft, prefix, suffix
            epoch += 1
        return batches


def run_fold(windows, coordinates, signals, trial_index, listens, fold, previous, output, benchmark, settings):
    device = signals.device
    rows = {split: np.flatnonzero(np.isin(windows.mixtures, mixtures)) for split, mixtures in fold.items()}
    baseline = json.loads((previous / "both.json").read_text())
    np.testing.assert_array_equal(rows["test"], baseline["test_rows"])
    by_split = {split: take(windows, ids) for split, ids in rows.items()}
    scaled, scale, _ = scale_windows(by_split)
    np.testing.assert_array_equal(scale, np.load(benchmark / "channel_scales.npy"))
    tensors = {split: torch.from_numpy(eeg).to(device) for split, eeg in scaled.items()}
    coords = {split: torch.from_numpy(coordinates[ids]).to(device) for split, ids in rows.items()}
    for split, ids in rows.items():
        np.testing.assert_array_equal(coordinates[ids, 2], by_split[split].labels)

    checkpoint = torch.load(previous / "both.pt", map_location="cpu", weights_only=True)
    encoder = train.DirectionDecoder("pool", two_scale=True).to(device).eval().requires_grad_(False)
    encoder.load_state_dict(checkpoint["model"])
    train_mixtures = set(fold["train"])
    crops = RandomCrops(signals, trial_index, [r for r in listens if r["mix_file"] in train_mixtures], scale)
    grid = encode_grid(encoder, signals, crops.scale)
    teacher, report = fit_teacher(encoder, grid, coords, by_split, settings["seed"], output / "teacher.pt")
    baseline_val = train.summarize_predictions(train.predict(encoder, tensors["val"], BATCH_SIZE), by_split["val"])
    report["baseline_validation"] = baseline_val
    write_json(output / "teacher.json", report)
    print(f"{output.name} teacher VAL {report['validation']['mean_subject_accuracy']:.2%} | "
          f"2 s baseline {baseline_val['mean_subject_accuracy']:.2%}", flush=True)

    students = TrialBatches(crops, grid, encoder, teacher, len(rows["train"]), settings["seed"])
    args = SimpleNamespace(seed=settings["seed"], out=output, epochs=settings["pool_epochs"],
                           patience=settings["patience"], batch_size=BATCH_SIZE)
    results = dict(baseline=baseline)
    for name, distill, forecast in VARIANTS:
        record = output / f"{name}.json"
        if record.exists():
            results[name] = json.loads(record.read_text())
            continue
        model, fit = train.train_model(name, "pool", "global", True, tensors, by_split, args, device,
                                       training_batches=students.sampler(distill, forecast),
                                       model_factory=ForecastStudent if forecast else None,
                                       auxiliary_loss=training_loss)
        pred = train.predict(model, tensors["test"], BATCH_SIZE)
        test = train.summarize_predictions(pred, by_split["test"])
        result = dict(fit=fit, test=test, test_rows=rows["test"].tolist(), predictions=pred.astype(int).tolist())
        write_json(record, result)
        results[name] = result
        print(f"{output.name} {name} TEST | mean participant {test['mean_subject_accuracy']:.2%}", flush=True)
    return results, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampling", type=Path, required=True)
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
    source = json.loads((args.sampling / "manifest.json").read_text())
    summary = json.loads((args.sampling / "summary.json").read_text())
    benchmark = Path(source["benchmark"])
    folds, settings = source["source"]["folds"], source["source"]["settings"]
    if summary["completed_folds"] != len(folds):
        parser.error("The sampling baseline must have complete folds")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    manifest = dict(source=str(args.sampling.resolve()), benchmark=str(benchmark), device=args.device,
                    modes=list(MODELS), history_blocks=HISTORY, temperature=TEMPERATURE,
                    distill_weight=DISTILL_WEIGHT, forecast_weight=FORECAST_WEIGHT, folds=folds)
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error("Output directory already contains a run with different settings")
    write_json(path, manifest)

    start = time.monotonic()
    print(f"Loading fixed-grid and trial EEG on {device}", flush=True)
    raw, _ = load_raw_windows()
    windows = concatenate_windows(raw.values())
    del raw
    listens = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, trial_index = load_trials(listens, device)
    coordinates = grid_coordinates(listens, trial_index)
    results, teachers = [], []
    for i, fold in enumerate(folds, start=1):
        name = f"fold_{i:02d}"
        folder = args.out / name
        folder.mkdir(exist_ok=True)
        result, teacher = run_fold(windows, coordinates, signals, trial_index, listens, fold, args.sampling / name,
                                   folder, benchmark / name, settings)
        results.append(result)
        teachers.append(dict(validation=teacher["validation"], test=teacher["test"],
                             baseline_validation=teacher["baseline_validation"]))
        summary, n_test = collect_out_of_fold(windows, results, MODELS, paired_baseline="baseline")
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=len(folds), n_test=n_test,
                   models=summary, teachers=teachers, elapsed_seconds=time.monotonic() - start))
    if n_test != len(windows.labels):
        raise ValueError("Expected exactly one held-out prediction per window")
    print(f"Finished {len(folds)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
