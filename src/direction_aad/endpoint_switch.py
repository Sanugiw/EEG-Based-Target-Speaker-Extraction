"""Train a causal direction decoder on switch-spanning windows with an optional switch loss."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from src.Encoder_NODE.config import CACHE_DIR, EEG_FS, TRIAL_SAMPLES
from src.direction_aad import train
from src.direction_aad.benchmark import collect_out_of_fold, take, write_json
from src.direction_aad.data import KEYPRESS_MARGIN, WINDOW, Windows
from src.direction_aad.sampling_experiment import crop_eeg, load_trials
from src.direction_aad.teacher_forecast import HistoryTeacher, contexts, encode_grid


HOP = EEG_FS
STARTS = np.arange(0, TRIAL_SAMPLES - WINDOW + 1, HOP)
ENDPOINTS = STARTS + WINDOW - 1
BATCH = 256
SWITCH_WEIGHT = 0.25
TOLERANCE = 2 * EEG_FS
MODELS = ("history_baseline", "endpoint_only", "endpoint_switch_head")


@dataclass
class Targets:
    direction: np.ndarray
    switch: np.ndarray
    switch_valid: np.ndarray
    after_switch: np.ndarray
    far_from_press: np.ndarray
    events: list


def make_targets(listens):
    """Direction at the final available sample, with a switch target for the last second."""
    shape = (len(listens), len(STARTS))
    direction = np.full(shape, -1, dtype=np.int8)
    switch, switch_valid, after_switch, far = (np.zeros(shape, dtype=bool) for _ in range(4))
    events = []
    for i, listen in enumerate(listens):
        state = np.full(TRIAL_SAMPLES, -1, dtype=np.int8)
        for start, end, side in listen["segments"]:
            state[start:end] = side
        changes = np.flatnonzero((state[1:] >= 0) & (state[:-1] >= 0) & (state[1:] != state[:-1])) + 1
        events.append((changes, state[changes]))
        direction[i] = state[ENDPOINTS]
        switch_valid[i] = (state[ENDPOINTS - HOP] >= 0) & (direction[i] >= 0)
        age = ENDPOINTS[:, None] - changes
        switch[i] = ((age >= 0) & (age < HOP)).any(axis=1)
        after_switch[i] = ((age >= 0) & (age < TOLERANCE)).any(axis=1)
        presses = np.asarray([start for start, _, _ in listen["segments"]])
        far[i] = ~((presses >= STARTS[:, None] - KEYPRESS_MARGIN) &
                   (presses <= ENDPOINTS[:, None] + 1 + KEYPRESS_MARGIN)).any(axis=1)
    return Targets(direction, switch, switch_valid, after_switch, far, events)


class EndpointDecoder(HistoryTeacher):
    """Use the same direction path in both arms and backpropagate the switch loss through it."""

    def __init__(self, shared_head):
        super().__init__(shared_head)
        self.recent = nn.Linear(train.WIDTH, train.WIDTH, bias=False)
        nn.init.zeros_(self.recent.weight)
        self.switch_head = nn.Sequential(nn.LayerNorm(train.WIDTH), nn.Linear(train.WIDTH, 1))

    def forward(self, context, recent):
        _, last = self.gru(context)
        hidden = last[0] + self.recent(recent)
        direction = self.shared_head(context[:, -1]) + self.correction(hidden)
        return direction.squeeze(-1), self.switch_head(hidden).squeeze(-1)


@torch.no_grad()
def encode_updates(encoder, signals, scale, *, recent_bandpower=False):
    """Encode each update using the latest two seconds and completed history blocks only."""
    grid = encode_grid(encoder, signals, scale)
    count = len(STARTS)
    ids = torch.arange(len(signals) * count, device=signals.device)
    starts = torch.from_numpy(STARTS).to(signals.device)
    project = encoder.head[:-1]
    history, recent, bandpower = [], [], []
    for batch in ids.split(BATCH):
        trial, offset = batch // count, starts[batch % count]
        current = project(encoder.encode(crop_eeg(signals, trial, offset, scale)))
        coords = torch.stack((trial, offset, torch.zeros_like(offset)), dim=1)
        history.append(contexts(grid, coords, current))
        # Normalize the shorter window independently and reuse the frozen waveform branch.
        latest = crop_eeg(signals, trial, offset + WINDOW - HOP, scale, HOP)
        recent.append(encoder.encode_waveform(latest))
        if recent_bandpower:
            power = train.log_power(latest, encoder.half_taper, encoder.half_bands)
            bandpower.append((power[:, encoder.left] - power[:, encoder.right]).flatten(1))
    features = (torch.cat(history), torch.cat(recent))
    return features + (torch.cat(bandpower),) if recent_bandpower else features


@torch.no_grad()
def predict(model, inputs, rows):
    model.eval()
    outputs = [model(*(feature[batch] for feature in inputs)) for batch in rows.split(BATCH)]
    return tuple(torch.cat(head) for head in zip(*outputs))


def fit(inputs, targets, train_rows, val_rows, legacy, use_switch, seed, path, max_epochs):
    torch.manual_seed(seed)
    device = inputs[0].device
    model = EndpointDecoder(legacy.shared_head).to(device)
    model.shared_head.load_state_dict(legacy.shared_head.state_dict())
    model.gru.load_state_dict(legacy.gru.state_dict())
    model.correction.load_state_dict(legacy.correction.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    rng = torch.Generator(device=device).manual_seed(seed)
    direction = torch.from_numpy(targets.direction.ravel()).float().to(device)
    change = torch.from_numpy(targets.switch.ravel()).float().to(device)
    change_valid = torch.from_numpy(targets.switch_valid.ravel()).to(device)
    supervised = train_rows[change_valid[train_rows]]
    positives = change[supervised].sum().clamp_min(1)
    pos_weight = (len(supervised) - positives) / positives
    train_rows = train_rows[direction[train_rows] >= 0]
    val_rows = val_rows[direction[val_rows] >= 0]
    val_label = direction[val_rows].cpu().numpy()
    best, best_epoch, history = -1, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = train_rows[torch.randperm(len(train_rows), device=device, generator=rng)]
        for batch in order.split(BATCH):
            score, switch_logit = model(*(stream[batch] for stream in inputs))
            loss = F.binary_cross_entropy_with_logits(score, direction[batch])
            if use_switch:
                aux = F.binary_cross_entropy_with_logits(switch_logit, change[batch], reduction="none",
                                                         pos_weight=pos_weight)
                valid = change_valid[batch]
                loss = loss + SWITCH_WEIGHT * (aux * valid).sum() / valid.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val_score, _ = predict(model, inputs, val_rows)
        val = train.metrics(val_score.cpu().numpy() >= 0, val_label)
        history.append(dict(epoch=epoch, validation=val))
        if val["balanced_accuracy"] > best:
            best, best_epoch = val["balanced_accuracy"], epoch
            torch.save(dict(model=model.state_dict(), epoch=epoch, auxiliary_switch=use_switch), path)
        if epoch - best_epoch >= 8:
            break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return model, dict(best_epoch=best_epoch, history=history, switch_positive_weight=pos_weight.item())


def event_counts(predictions, labels, events, step=1):
    """Match direction flips to annotated switches with the same destination within ±2 seconds."""
    delays, n_true, n_pred = [], 0, 0
    ticks = ENDPOINTS[::step] + 1  # time at which the decision is emitted
    for pred, label, (changes, sides) in zip(predictions[:, ::step], labels[:, ::step], events):
        valid = label >= 0
        if not valid.any():
            continue
        eligible = (changes > ticks[np.flatnonzero(valid)[0]]) & (changes <= ticks[np.flatnonzero(valid)[-1]])
        changed = np.flatnonzero(valid[:-1] & valid[1:] & (pred[:-1] != pred[1:])) + 1
        unmatched = np.ones(len(changed), dtype=bool)
        n_pred += len(changed)
        n_true += int(eligible.sum())
        for time, side in zip(changes[eligible], sides[eligible]):
            delta = ticks[changed] - time
            candidates = np.flatnonzero(unmatched & (pred[changed] == side) & (np.abs(delta) <= TOLERANCE))
            if len(candidates):
                match = candidates[np.argmin(np.abs(delta[candidates]))]
                unmatched[match] = False
                delays.append(float(delta[match] / EEG_FS))
    return dict(n_true=n_true, n_pred=n_pred, n_trials=len(labels), delays=delays)


def summarize_events(groups):
    delays = np.concatenate([group["delays"] for group in groups])
    n_true, n_pred, n_trials = (sum(group[key] for group in groups) for key in ("n_true", "n_pred", "n_trials"))
    return dict(f1=2 * len(delays) / max(n_true + n_pred, 1), recall=len(delays) / max(n_true, 1),
                false_switches_per_trial=(n_pred - len(delays)) / n_trials,
                median_signed_delay_s=float(np.median(delays)) if len(delays) else None,
                median_absolute_delay_s=float(np.median(np.abs(delays))) if len(delays) else None,
                n_true=n_true, n_pred=n_pred, n_matched=len(delays))


def run_fold(folder, manifest, recordings, signals, targets, plan, seed, epochs):
    device = signals.device
    count = len(STARTS)
    rows = {}
    for split, mixtures in plan.items():
        selected = np.flatnonzero(np.isin([r["mix_file"] for r in recordings], mixtures))
        rows[split] = torch.from_numpy((selected[:, None] * count + np.arange(count)).ravel()).to(device)
    enc_dir = Path(manifest["source"]) / folder.name
    teacher_dir = Path(manifest["root"]) / folder.name
    scale_path = Path(manifest["benchmark"]) / folder.name / "channel_scales.npy"
    encoder = train.DirectionDecoder("pool", two_scale=True).to(device).eval().requires_grad_(False)
    encoder.load_state_dict(torch.load(enc_dir / "both.pt", map_location="cpu", weights_only=True)["model"])
    prior = HistoryTeacher(encoder.head[-1]).to(device).eval().requires_grad_(False)
    prior.load_state_dict(torch.load(teacher_dir / "teacher.pt", map_location=device, weights_only=True))
    scale = torch.from_numpy(np.load(scale_path))[None, :, None].to(device)
    print(f"{folder.name}: encoding fixed one-second updates", flush=True)
    inputs = encode_updates(encoder, signals, scale)
    test_ids = rows["test"].cpu().numpy()
    test_trials = test_ids[::count] // count
    labels = targets.direction[test_trials]
    known = labels.ravel() >= 0
    results = {}
    for name in MODELS:
        if name == "history_baseline":
            with torch.inference_mode():
                logits = torch.cat([prior(inputs[0][batch]) for batch in rows["test"].split(BATCH)])
            details, switch_scores = {}, None
        else:
            use_switch = name == "endpoint_switch_head"
            model, details = fit(inputs, targets, rows["train"], rows["val"], prior, use_switch, seed,
                                 folder / f"{name}.pt", epochs)
            logits, auxiliary = predict(model, inputs, rows["test"])
            switch_scores = auxiliary.cpu().numpy() if use_switch else None
        pred = (logits.cpu().numpy() >= 0).reshape(labels.shape)
        events = [targets.events[i] for i in test_trials]
        result = dict(fit=details, test_rows=test_ids[known].tolist(), predictions=pred.ravel()[known].tolist(),
                      events={str(step): event_counts(pred, labels, events, step) for step in (1, 2)})
        if switch_scores is not None:
            valid = targets.switch_valid[test_trials].ravel()
            result["switch_head_ap"] = float(average_precision_score(targets.switch[test_trials].ravel()[valid],
                                                                     switch_scores[valid]))
        results[name] = result
        accuracy = (pred.ravel()[known] == labels.ravel()[known]).mean()
        print(f"{folder.name} {name} | labeled update accuracy {accuracy:.2%}", flush=True)
    return results


def summarize(results, base, targets, models=MODELS, paired_baseline="endpoint_only"):
    summary, n = collect_out_of_fold(base, results, models, paired_baseline=paired_baseline)
    for name, output in summary.items():
        folds = [fold[name] for fold in results]
        rows = np.concatenate([fold["test_rows"] for fold in folds])
        pred = np.concatenate([fold["predictions"] for fold in folds])
        recent = targets.after_switch.ravel()[rows]
        output["first_two_seconds_after_switch"] = train.summarize_predictions(pred[recent], take(base, rows[recent]))
        every_two = rows % len(STARTS) % 2 == 0
        output["two_second_cadence"] = train.summarize_predictions(pred[every_two], take(base, rows[every_two]))
        output["switch_metrics"] = {str(step): summarize_events([fold["events"][str(step)] for fold in folds])
                                    for step in (1, 2)}
        if "switch_head_ap" in folds[0]:
            output["switch_head_ap_mean_fold"] = float(np.mean([fold["switch_head_ap"] for fold in folds]))
    return summary, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    manifest = json.loads((args.teacher_run / "manifest.json").read_text())
    teacher_summary = json.loads((args.teacher_run / "summary.json").read_text())
    if teacher_summary["completed_folds"] != len(manifest["folds"]):
        parser.error("Complete teacher folds are required")
    manifest["root"] = str(args.teacher_run.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    config = dict(teacher=manifest, models=list(MODELS), update_seconds=HOP / EEG_FS,
                  first_output_seconds=WINDOW / EEG_FS, switch_target_seconds=HOP / EEG_FS,
                  switch_loss_weight=SWITCH_WEIGHT, matching_tolerance_seconds=TOLERANCE / EEG_FS,
                  seed=args.seed, max_epochs=args.epochs, device=args.device)
    if path.exists() and json.loads(path.read_text()) != config:
        parser.error("Output directory already contains a run with different settings")
    write_json(path, config)

    start = time.monotonic()
    listens = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, trial_index = load_trials(listens, device)
    listens.sort(key=lambda r: trial_index[r["subject"], r["trial"]])
    targets = make_targets(listens)
    count = len(STARTS)
    labels = targets.direction.ravel()
    windows = Windows(np.empty((len(labels), 0, 0)), labels,
                      np.repeat([r["subject"] for r in listens], count),
                      np.repeat([r["mix_file"] for r in listens], count), targets.far_from_press.ravel())
    results = []
    for i, fold in enumerate(manifest["folds"], start=1):
        folder = args.out / f"fold_{i:02d}"
        folder.mkdir(exist_ok=True)
        file = folder / "results.json"
        if file.exists():
            results.append(json.loads(file.read_text()))
        else:
            results.append(run_fold(folder, manifest, listens, signals, targets, fold, args.seed, args.epochs))
            write_json(file, results[-1])
        summary, n = summarize(results, windows, targets)
        write_json(args.out / "summary.json", dict(completed_folds=i, total_folds=len(manifest["folds"]), n_test=n,
                   models=summary, elapsed_seconds=time.monotonic() - start))
    if n != int((labels >= 0).sum()):
        raise ValueError("Expected exactly one out-of-fold prediction per labeled update")
    print(f"Completed {len(results)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
