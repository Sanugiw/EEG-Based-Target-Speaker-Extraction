"""Compare EEG-only quarter-second causal TCNs on the saved AASD trial folds."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.Encoder_NODE.config import CACHE_DIR, CHANNELS, EEG_FS, MIRROR_PERM
from src.direction_aad import endpoint_switch, train
from src.direction_aad.benchmark import write_json
from src.direction_aad.confidence_switch import Rule, apply_rule, select_rules
from src.direction_aad.data import LEFT, RIGHT, WINDOW, Windows
from src.direction_aad.sampling_experiment import crop_eeg, load_trials


TOKEN = EEG_FS // 4
TOKEN_HOP = endpoint_switch.HOP // TOKEN
RECENT_TOKENS = WINDOW // TOKEN
DILATIONS = (1, 2, 4, 8)
UPDATES = len(endpoint_switch.STARTS)
BASELINE = "confidence_and_switch"
ARMS = ("tcn", "paired_tcn")
MODELS = (BASELINE, "raw_endpoint", *(name for arm in ARMS for name in (f"{arm}_raw", arm)))
PATCH_FEATURES = 8
WIDTH = train.WIDTH
PATIENCE = 8


class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH, kernel_size=3, dilation=dilation)
        self.padding = 2 * dilation
        self.dropout = nn.Dropout(0.15)

    def forward(self, features):
        normalized = self.norm(features).transpose(1, 2)
        update = self.conv(F.pad(normalized, (self.padding, 0))).transpose(1, 2)
        return features + self.dropout(F.gelu(update))


class CausalTCN(nn.Module):
    """Each waveform token uses one completed quarter-second of EEG."""

    def __init__(self, paired):
        super().__init__()
        self.paired = paired
        self.temporal_filters = nn.Linear(TOKEN, PATCH_FEATURES, bias=False)
        if paired:
            self.register_buffer("left", torch.tensor(LEFT))
            self.register_buffer("right", torch.tensor(RIGHT))
            midline = [i for i, j in enumerate(MIRROR_PERM) if i == j]
            self.register_buffer("midline", torch.tensor(midline))
            self.hemisphere = nn.Linear(len(LEFT) * PATCH_FEATURES, WIDTH)
            self.spatial = nn.Linear(2 * WIDTH + len(midline) * PATCH_FEATURES, WIDTH)
        else:
            self.spatial = nn.Linear(len(CHANNELS) * PATCH_FEATURES, WIDTH)
        self.recent = nn.Conv1d(WIDTH, WIDTH, kernel_size=RECENT_TOKENS)
        self.history = nn.Sequential(*(TemporalBlock(dilation) for dilation in DILATIONS))
        self.spectral = nn.Sequential(nn.LayerNorm(3 * len(LEFT) * len(train.BANDS)),
                                      nn.Linear(3 * len(LEFT) * len(train.BANDS), WIDTH), nn.GELU())
        self.readout = nn.Sequential(nn.LayerNorm(3 * WIDTH), nn.Dropout(0.25),
                                     nn.Linear(3 * WIDTH, WIDTH), nn.GELU())
        self.direction = nn.Linear(WIDTH, 1)
        self.switch = nn.Linear(WIDTH, 1)

    def forward(self, eeg, bands, scale):
        patches = eeg.reshape(len(eeg), -1, TOKEN, len(CHANNELS)).transpose(-2, -1)
        patches = ((patches - patches.mean(-1, keepdim=True)) / scale[None, None, :, None]).clamp(-8, 8)
        waveform = F.gelu(self.temporal_filters(patches))
        if self.paired:
            left = F.gelu(self.hemisphere(waveform[:, :, self.left].flatten(2)))
            right = F.gelu(self.hemisphere(waveform[:, :, self.right].flatten(2)))
            midline = waveform[:, :, self.midline].flatten(2)
            waveform = torch.cat((left - right, (left + right) / 2, midline), dim=-1)
        else:
            waveform = waveform.flatten(2)
        tokens = F.gelu(self.spatial(waveform))
        # Match the first output at 2 s and emit at the saved one-second endpoints.
        recent = self.recent(tokens.transpose(1, 2))[:, :, ::TOKEN_HOP].transpose(1, 2)
        history = self.history(tokens)[:, RECENT_TOKENS - 1 :: TOKEN_HOP]
        hidden = self.readout(torch.cat((recent, history, self.spectral(bands)), dim=-1))
        return self.direction(hidden).squeeze(-1).float(), self.switch(hidden).squeeze(-1).float()


@torch.no_grad()
def band_features(signals, scale):
    """Cache signed band powers from the current two seconds and their two halves."""
    device = signals.device
    half = WINDOW // 2
    starts = torch.arange(0, signals.shape[1] - WINDOW + 1, endpoint_switch.HOP, device=device)
    taper = torch.hann_window(WINDOW, device=device)
    half_taper = torch.hann_window(half, device=device)
    bank = train.filter_bank(WINDOW).to(device)
    half_bank = train.filter_bank(half).to(device)
    pairs_left, pairs_right = torch.tensor(LEFT, device=device), torch.tensor(RIGHT, device=device)
    ids = torch.arange(len(signals) * len(starts), device=device)
    output = []
    for batch in ids.split(endpoint_switch.BATCH):
        eeg = crop_eeg(signals, batch // len(starts), starts[batch % len(starts)], scale[None, :, None])
        whole = train.log_power(eeg, taper, bank)
        halves = train.log_power(eeg.unflatten(-1, (2, half)), half_taper, half_bank)
        power = torch.cat((whole.unsqueeze(-2), halves), dim=-2)
        output.append((power[:, pairs_left] - power[:, pairs_right]).flatten(1).half())
    return torch.cat(output).reshape(len(signals), len(starts), -1)


@torch.no_grad()
def predict(model, signals, bands, scale, trial_ids, batch_size, amp):
    model.eval()
    with torch.autocast(signals.device.type, torch.bfloat16, enabled=amp):
        outputs = [model(signals[batch], bands[batch].float(), scale) for batch in trial_ids.split(batch_size)]
    return tuple(torch.cat(head).cpu().numpy() for head in zip(*outputs))


def fit(model, path, signals, bands, scale, targets, trials, use_switch, args):
    device = signals.device
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = torch.Generator(device=device).manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    direction = torch.as_tensor(targets.direction, device=device).float()
    valid = torch.as_tensor(targets.switch_valid, device=device)
    change = torch.as_tensor(targets.switch, device=device).float()
    positives = (change[trials["train"]] * valid[trials["train"]]).sum().clamp_min(1)
    pos_weight = (valid[trials["train"]].sum() - positives) / positives
    val_labels = targets.direction[trials["val"].cpu().numpy()]
    val_known = val_labels >= 0
    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        order = torch.randperm(len(trials["train"]), device=device, generator=rng)
        for batch in trials["train"][order].split(args.batch_size):
            targets_batch = direction[batch]
            known = targets_batch >= 0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, torch.bfloat16, enabled=amp):
                score, cue = model(signals[batch], bands[batch].float(), scale)
                direction_loss = F.binary_cross_entropy_with_logits(score, targets_batch.clamp_min(0), reduction="none")
                loss = (direction_loss * known).sum() / known.sum().clamp_min(1)
                if use_switch:
                    cue_loss = F.binary_cross_entropy_with_logits(cue, change[batch], pos_weight=pos_weight,
                                                                  reduction="none")
                    mask = valid[batch]
                    loss += endpoint_switch.SWITCH_WEIGHT * (cue_loss * mask).sum() / mask.sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_score, _ = predict(model, signals, bands, scale, trials["val"], args.batch_size, amp)
        stats = train.metrics(val_score[val_known] >= 0, val_labels[val_known])
        score = stats["balanced_accuracy"]
        history.append(stats)
        improved = score > best
        if improved:
            best, best_epoch = score, epoch
            temporary = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), epoch=epoch), temporary)
            temporary.replace(path)
        print(f"{path.stem} epoch {epoch:02d} | val balanced {score:.2%} | {time.monotonic()-started:.1f}s"
              + (" | best" if improved else ""), flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return dict(best_epoch=best_epoch, history=history, bfloat16=amp)


def run_fold(folder, reference_folder, fold, signals, targets, subjects, args):
    device = signals.device
    scale = torch.from_numpy(np.load(reference_folder / "channel_scales.npy")).to(device)
    bands = band_features(signals, scale)
    trials = {split: torch.from_numpy(ids).to(device) for split, ids in fold.items()}
    val, test = fold["val"], fold["test"]
    known = targets.direction[test] >= 0
    rows = test[:, None] * UPDATES + np.arange(UPDATES)
    reference = json.loads((reference_folder / "results.json").read_text())["models"]
    for name in (BASELINE, "raw_endpoint"):
        np.testing.assert_array_equal(reference[name]["test_rows"], rows[known])
    models = {name: reference[name] for name in (BASELINE, "raw_endpoint")}
    labels, events = targets.direction[test], [targets.events[i] for i in test]
    choices, details = {}, {}
    for name in ARMS:
        proposed = {}
        for use_switch, kind in ((False, "direction"), (True, "switch")):
            torch.manual_seed(args.seed)
            model = CausalTCN(paired=name == "paired_tcn").to(device)
            checkpoint = folder / f"{name}_{kind}.pt"
            fitted = checkpoint.with_suffix(".json")
            if fitted.is_file():
                model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
                details[checkpoint.stem] = json.loads(fitted.read_text())
            else:
                details[checkpoint.stem] = fit(model, checkpoint, signals, bands, scale, targets, trials,
                                                use_switch, args)
                write_json(fitted, details[checkpoint.stem])
            amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
            proposed[kind] = {split: predict(model, signals, bands, scale, trials[split], args.batch_size,
                                             amp)[int(use_switch)] for split in ("val", "test")}
        direction, switch = proposed["direction"], proposed["switch"]
        choice = select_rules(direction["val"], switch["val"], targets.direction[val], subjects[val])[BASELINE]
        choices[name] = choice
        filtered = apply_rule(direction["test"], Rule(**choice["rule"]), switch["test"])
        for key, pred in ((f"{name}_raw", direction["test"] >= 0), (name, filtered)):
            models[key] = dict(test_rows=rows[known].tolist(), predictions=pred[known].tolist(),
                               events={str(step): endpoint_switch.event_counts(pred, labels, events, step)
                                       for step in (1, 2)})
    return dict(models=models, validation=choices, fits=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32, help="Whole trials per batch")
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the five-fold experiment")
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must both be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    source = json.loads((args.reference / "manifest.json").read_text())
    prior = json.loads((args.reference / "summary.json").read_text())
    if prior["completed_folds"] != len(source["folds"]):
        parser.error("The baseline must contain all trial folds")
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "manifest.json"
    manifest = dict(reference=str(args.reference.resolve()), seed=args.seed, epochs=args.epochs,
                    batch_size=args.batch_size, models=list(MODELS), token_seconds=TOKEN / EEG_FS,
                    waveform_history_seconds=(1 + 2 * sum(DILATIONS)) * TOKEN / EEG_FS,
                    first_output_seconds=2, update_seconds=1, folds=source["folds"])
    if file.is_file() and json.loads(file.read_text()) != manifest:
        parser.error("The output directory already contains a run with different settings")
    write_json(file, manifest)
    recordings = json.loads((CACHE_DIR / "listens.json").read_text())
    print(f"Loading {len(recordings)} EEG trials", flush=True)
    signals, index = load_trials(recordings, torch.device("cuda"))
    recordings.sort(key=lambda row: index[row["subject"], row["trial"]])
    subjects = np.array([row["subject"] for row in recordings])
    mixtures = np.array([row["mix_file"] for row in recordings])
    targets = endpoint_switch.make_targets(recordings)
    labels = targets.direction.ravel()
    windows = Windows(np.empty((len(labels), 0, 0)), labels, np.repeat(subjects, UPDATES),
                      np.repeat(mixtures, UPDATES), targets.far_from_press.ravel())
    results, choices = [], []
    for i, membership in enumerate(source["folds"], 1):
        fold = {split: np.sort([index[tuple(trial)] for trial in rows]) for split, rows in membership.items()}
        if not np.array_equal(np.sort(np.concatenate(list(fold.values()))), np.arange(len(signals))):
            raise ValueError(f"Fold {i} does not partition the trials")
        folder = args.out / f"fold_{i:02d}"
        folder.mkdir(exist_ok=True)
        file = folder / "results.json"
        if file.is_file():
            output = json.loads(file.read_text())
        else:
            print(f"{folder.name}: comparing both TCN architectures on the saved trial split", flush=True)
            output = run_fold(folder, args.reference / folder.name, fold, signals, targets, subjects, args)
            write_json(file, output)
        results.append(output["models"])
        choices.append(output["validation"])
        summary, n = endpoint_switch.summarize(results, windows, targets, models=MODELS, paired_baseline=BASELINE)
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=len(source["folds"]),
                   n_test=n, models=summary, validation_choices=choices, elapsed_seconds=time.monotonic()-start,
                   peak_reserved_gpu_mib=torch.cuda.max_memory_reserved() / 2**20))
        print(f"{i}/{len(source['folds'])} folds | mean participant accuracy at two-second scoring", flush=True)
        for name in MODELS:
            print(f"  {name}: {summary[name]['two_second_cadence']['mean_subject_accuracy']:.2%}", flush=True)
    if n != prior["n_test"]:
        raise ValueError("The completed run scored a different set of updates than the reference")
    print(f"Completed {len(source['folds'])} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
