"""Train the NODE_V2 conv ear path on the saved AASD direction trial folds."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.Encoder_NODE.config import CACHE_DIR
from src.NODE_V2 import config as node_config
from src.NODE_V2.model import ConvTime, EarHead, SubjectAdapter
from src.direction_aad import endpoint_switch, train
from src.direction_aad.benchmark import write_json
from src.direction_aad.data import Windows
from src.direction_aad.sampling_experiment import load_trials


BASELINE = "confidence_and_switch"
MODELS = (BASELINE, "raw_endpoint", "node_v2_ear")
FRAMES = node_config.MODEL_FS
WINDOW = 2 * FRAMES
WARMUP = 2 * FRAMES
CROP = 12 * FRAMES
UPDATES = len(endpoint_switch.STARTS)


class NodeEarDecoder(nn.Module):
    """The adapter, convolutional fast path, and attended-ear head of convside_fs."""

    def __init__(self, n_subjects, *, with_adapter=True):
        super().__init__()
        self.adapter = SubjectAdapter(n_subjects, node_config.N_CH) if with_adapter else None
        self.time = ConvTime()
        self.gru_f = nn.GRU(node_config.K_CTRL, node_config.D_FAST, batch_first=True)
        self.ear = EarHead()

    def forward(self, eeg, lateralization, subjects):
        adapted = self.adapter(eeg, subjects) if self.adapter is not None else eeg
        fast, _ = self.gru_f(self.time(adapted))
        return self.ear.readout(lateralization, fast)


def normalize(eeg, scale):
    return (eeg.transpose(1, 2) / scale[None, :, None]).clamp(-8, 8).contiguous()


@torch.no_grad()
def cache_lateralization(signals, scale, head):
    output = None
    for start in range(0, len(signals), 4):
        eeg = signals[start:start + 4].to(scale.device)
        features = head.lateralization(normalize(eeg, scale))
        if output is None:
            output = torch.empty((len(signals), *features.shape[1:]), device=signals.device, dtype=torch.float16)
        output[start:start + len(eeg)].copy_(features)
    return output


@torch.no_grad()
def predict(model, signals, lateralization, subjects, scale, rows, batch_size, *, pool_seconds=2):
    model.eval()
    scores = []
    frames = int(pool_seconds * FRAMES)
    for batch in rows.split(batch_size):
        logits = model(normalize(signals[batch].to(scale.device), scale),
                       lateralization[batch].to(device=scale.device, dtype=torch.float32),
                       subjects[batch].to(scale.device))
        scores.append(F.avg_pool1d(logits[:, None, WINDOW - frames:], frames, FRAMES)[:, 0])
    return torch.cat(scores).cpu().numpy()


def train_ear(model, signals, lat, subjects, scale, frame_labels, targets, rows, path, args):
    storage = signals.device
    device = scale.device
    rng = torch.Generator(device=storage).manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=node_config.LR[1], weight_decay=node_config.WEIGHT_DECAY)
    frame_offsets = torch.arange(CROP, device=storage)
    sample_offsets = torch.arange(2 * CROP, device=storage)
    val_labels = targets.direction[rows["val"].cpu().numpy()]
    known_val = val_labels >= 0
    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        order = torch.randperm(len(rows["train"]), device=storage, generator=rng)
        for ids in rows["train"][order].split(args.batch_size):
            offset = torch.randint(0, lat.shape[1] - CROP + 1, (len(ids), 1), device=storage, generator=rng)
            frames = offset + frame_offsets
            samples = 2 * offset + sample_offsets
            eeg = normalize(signals[ids[:, None], samples].to(device), scale)
            lateral = lat[ids[:, None], frames].to(device=device, dtype=torch.float32)
            score = model(eeg, lateral, subjects[ids].to(device))[:, WARMUP:]
            y = frame_labels[ids[:, None], frames][:, WARMUP:].to(device)
            known = y >= 0
            losses = F.binary_cross_entropy_with_logits(score, y.clamp_min(0), reduction="none")
            loss = (losses * known).sum() / known.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), node_config.GRAD_CLIP)
            optimizer.step()
        scores = predict(model, signals, lat, subjects, scale, rows["val"], args.eval_batch_size)
        metrics = train.metrics(scores[known_val] >= 0, val_labels[known_val])
        history.append(metrics)
        value = metrics["balanced_accuracy"]
        improved = value > best
        if improved:
            best, best_epoch = value, epoch
            temporary = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), epoch=epoch), temporary)
            temporary.replace(path)
        print(f"{path.parent.name} epoch {epoch:02d} | val balanced {value:.2%} | "
              f"{time.monotonic()-start:.1f}s" + (" | best" if improved else ""), flush=True)
        if epoch - best_epoch >= node_config.PATIENCE:
            break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return dict(best_epoch=best_epoch, history=history)


def run_fold(folder, reference, fold, signals, subjects, n_subjects, frame_labels, targets, args):
    device = signals.device
    model = NodeEarDecoder(n_subjects).to(device)
    scale = torch.from_numpy(np.load(reference / "channel_scales.npy")).to(device)
    reference = json.loads((reference / "results.json").read_text())["models"]
    test = fold["test"]
    labels = targets.direction[test]
    known = labels >= 0
    updates = test[:, None] * UPDATES + np.arange(UPDATES)
    for name in (BASELINE, "raw_endpoint"):
        np.testing.assert_array_equal(reference[name]["test_rows"], updates[known])
    models = {name: reference[name] for name in (BASELINE, "raw_endpoint")}
    rows = {split: torch.from_numpy(ids).to(device) for split, ids in fold.items()}
    print(f"{folder.name}: computing NODE_V2's causal band powers", flush=True)
    lat = cache_lateralization(signals, scale, model.ear)
    fit = train_ear(model, signals, lat, subjects, scale, frame_labels, targets, rows, folder / "ear.pt", args)
    prediction = predict(model, signals, lat, subjects, scale, rows["test"], args.eval_batch_size) >= 0
    events = [targets.events[i] for i in test]
    models["node_v2_ear"] = dict(test_rows=updates[known].tolist(), predictions=prediction[known].tolist(),
                                events={str(step): endpoint_switch.event_counts(prediction, labels, events, step)
                                        for step in (1, 2)})
    return dict(models=models, fit=fit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this experiment")
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1:
        parser.error("Epochs and batch sizes must be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    started = time.monotonic()
    source = json.loads((args.reference / "manifest.json").read_text())
    prior = json.loads((args.reference / "summary.json").read_text())
    if prior["completed_folds"] != len(source["folds"]):
        parser.error("Complete trial reference folds are required")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(reference=str(args.reference.resolve()), folds=source["folds"], seed=args.seed,
                    max_epochs=args.epochs, batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
                    models=list(MODELS), warmup_training_seconds=WARMUP / FRAMES, training_crop_seconds=CROP / FRAMES,
                    eeg="Released EEG with reference fold's training-only channel scales, clipped to +/-8",
                    first_output_seconds=2, update_seconds=1, logit_pool_seconds=2)
    path = args.out / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        parser.error("The output directory already contains a run with different settings")
    write_json(path, manifest)
    recordings = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, index = load_trials(recordings, device)
    recordings.sort(key=lambda row: index[row["subject"], row["trial"]])
    subjects = np.array([row["subject"] for row in recordings])
    names, subject_ids = np.unique(subjects, return_inverse=True)
    mixtures = np.array([row["mix_file"] for row in recordings])
    targets = endpoint_switch.make_targets(recordings)
    frame_labels = np.full((len(recordings), signals.shape[1]), -1, dtype=np.int8)
    for i, recording in enumerate(recordings):
        for start, end, side in recording["segments"]:
            frame_labels[i, start:end] = side
    frame_labels = torch.from_numpy(frame_labels[:, 1::2].copy()).to(device=device, dtype=torch.float32)
    subject_ids = torch.from_numpy(subject_ids).to(device)
    labels = targets.direction.ravel()
    windows = Windows(np.empty((len(labels), 0, 0)), labels, np.repeat(subjects, UPDATES),
                      np.repeat(mixtures, UPDATES), targets.far_from_press.ravel())
    results = []
    for i, membership in enumerate(source["folds"], 1):
        fold = {split: np.sort([index[tuple(key)] for key in keys]) for split, keys in membership.items()}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(fold.values()))), np.arange(len(signals)))
        folder = args.out / f"fold_{i:02d}"
        folder.mkdir(exist_ok=True)
        file = folder / "results.json"
        if file.is_file():
            output = json.loads(file.read_text())
        else:
            torch.manual_seed(args.seed)
            output = run_fold(folder, args.reference / folder.name, fold, signals, subject_ids, len(names),
                              frame_labels, targets, args)
            write_json(file, output)
        results.append(output["models"])
        summary, n = endpoint_switch.summarize(results, windows, targets, models=MODELS, paired_baseline=BASELINE)
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=len(source["folds"]),
                   n_test=n, models=summary, elapsed_seconds=time.monotonic()-started,
                   peak_reserved_gpu_mib=torch.cuda.max_memory_reserved() / 2**20))
        model = summary["node_v2_ear"]
        print(f"{i}/{len(source['folds'])} folds | NODE_V2 {model['mean_subject_accuracy']:.2%} at 1s, "
              f"{model['two_second_cadence']['mean_subject_accuracy']:.2%} at 2s", flush=True)
    if n != prior["n_test"]:
        raise ValueError("The completed run scored a different set of updates than the reference")
    print(f"Completed {len(source['folds'])} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
