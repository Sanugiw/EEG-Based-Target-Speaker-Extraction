"""Compare EEG direction decoders on identical two-second windows."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.Encoder_NODE.config import CHANNELS, EEG_FS, MIRROR_PERM
from src.direction_aad.data import LEFT, RIGHT, WINDOW, load_raw_windows, scale_windows


BANDS = ((4, 8), (8, 13), (13, 30))
WIDTH = 64


def filter_bank(samples):
    freq = torch.fft.rfftfreq(samples, d=1 / EEG_FS)
    bands = torch.stack([(freq >= low) & (freq < high) for low, high in BANDS], dim=-1).float()
    return bands / bands.sum(dim=0)


def log_power(eeg, taper, bands):
    power = torch.fft.rfft(eeg * taper, norm="ortho").abs().square() @ bands
    return power.clamp_min(1e-6).log()


class DirectionDecoder(nn.Module):
    def __init__(self, readout, two_scale=False):
        super().__init__()
        n_ch = len(CHANNELS)
        self.register_buffer("left", torch.tensor(LEFT))
        self.register_buffer("right", torch.tensor(RIGHT))
        groups = ("FP", "AF", "F", "FT", "FC", "T", "C", "TP", "CP", "P", "PO", "CB", "O")
        prefixes = [CHANNELS[i].rstrip("123456789") for i in LEFT]
        regions = torch.tensor([[prefix == group for group in groups] for prefix in prefixes], dtype=torch.float32)
        self.register_buffer("regions", regions / regions.sum(dim=0).clamp_min(1))
        self.register_buffer("bands", filter_bank(WINDOW))
        self.register_buffer("taper", torch.hann_window(WINDOW))
        n_spectral = (len(LEFT) + 2 * len(groups)) * len(BANDS)
        self.spectral = nn.Sequential(nn.LayerNorm(n_spectral), nn.Linear(n_spectral, WIDTH), nn.GELU())

        self.temporal_filters = nn.ModuleList(nn.Conv1d(n_ch, n_ch, k, padding=k // 2, groups=n_ch)
                                              for k in (7, 17, 33))
        self.spatial = nn.Sequential(nn.Conv1d(n_ch * len(self.temporal_filters), WIDTH, 1),
                                     nn.BatchNorm1d(WIDTH), nn.GELU(), nn.AvgPool1d(4))
        self.temporal = nn.Sequential(nn.Conv1d(WIDTH, WIDTH, 5, padding=2, groups=WIDTH),
                                      nn.Conv1d(WIDTH, WIDTH, 1), nn.BatchNorm1d(WIDTH), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(2 * WIDTH), nn.Dropout(0.25), nn.Linear(2 * WIDTH, WIDTH),
                                  nn.GELU(), nn.Linear(WIDTH, 1))
        self.readout = readout
        self.reduce_time = (nn.GRU(WIDTH, WIDTH, batch_first=True) if readout == "gru" else
                            nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.GELU()))
        self.half_spectral = None
        if two_scale:
            self.register_buffer("half_bands", filter_bank(WINDOW // 2))
            self.register_buffer("half_taper", torch.hann_window(WINDOW // 2))
            n_half = 2 * len(LEFT) * len(BANDS)
            with torch.random.fork_rng(devices=[]):
                projection = nn.Linear(n_half, WIDTH, bias=False)
                nn.init.zeros_(projection.weight)
            self.half_spectral = nn.Sequential(nn.LayerNorm(n_half), projection)

    def encode(self, eeg):
        power = log_power(eeg, self.taper, self.bands).transpose(1, 2)
        left, right = power[:, :, self.left], power[:, :, self.right]
        difference, average = left - right, (left + right) / 2
        spectral = torch.cat((difference, difference @ self.regions, average @ self.regions), dim=-1).flatten(1)
        spectral = self.spectral(spectral)
        if self.half_spectral is not None:
            halves = eeg.unflatten(-1, (2, WINDOW // 2))
            half_power = log_power(halves, self.half_taper, self.half_bands)
            half_difference = half_power[:, self.left] - half_power[:, self.right]
            spectral = spectral + self.half_spectral(half_difference.flatten(1))

        return torch.cat((spectral, self.encode_waveform(eeg)), dim=-1)

    def encode_waveform(self, eeg):
        features = self.spatial(torch.cat([conv(eeg) for conv in self.temporal_filters], dim=1))
        features = features + self.temporal(features)
        if self.readout == "gru":
            _, last = self.reduce_time(features.transpose(1, 2).contiguous())
            return last[0]
        return self.reduce_time(torch.cat((features.mean(-1), features.std(-1, correction=0)), dim=-1))

    def forward(self, eeg):
        return self.head(self.encode(eeg)).squeeze(-1)


def metrics(predictions, labels):
    correct = predictions == labels
    recall = [float(correct[labels == side].mean()) if np.any(labels == side) else None for side in (0, 1)]
    return dict(n=len(labels), accuracy=float(correct.mean()) if len(labels) else None,
                balanced_accuracy=float(np.mean(recall)) if None not in recall else None,
                recall_left=recall[0], recall_right=recall[1])


@torch.inference_mode()
def predict(model, eeg, batch_size):
    model.eval()
    return torch.cat([model(batch.float()) for batch in eeg.split(batch_size)]).cpu().numpy() >= 0


def train_model(name, readout, calibration, two_scale, tensors, windows, args, device, training_batches=None,
                model_factory=None, auxiliary_loss=None):
    torch.manual_seed(args.seed)  # shared weights start identically
    model = (DirectionDecoder(readout, two_scale) if model_factory is None else model_factory()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-4)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    mirror = torch.tensor(MIRROR_PERM, device=device)
    pair_index = torch.minimum(torch.arange(len(CHANNELS), device=device), mirror)
    train = tensors["train"]
    targets = torch.from_numpy(windows["train"].labels).float().to(device)
    if training_batches is None:
        def grid_batches():
            permutation = torch.randperm(len(train), generator=rng, device=device)
            for batch in permutation.split(args.batch_size):
                yield train[batch].float(), targets[batch]
        training_batches = grid_batches
    val_labels = windows["val"].labels
    history = []
    best, best_epoch = -1, 0
    path = args.out / f"{name}.pt"
    n_params = sum(weight.numel() for weight in model.parameters())
    print(f"{name}: {n_params:,} trainable parameters", flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        losses = []
        for x, y, *extra in training_batches():
            flip = torch.rand(len(y), generator=rng, device=device) < 0.5
            x = torch.where(flip[:, None, None], x[:, mirror], x)
            y = torch.where(flip, 1 - y, y)
            keep = torch.rand((len(y), len(CHANNELS)), generator=rng, device=device) >= 0.05
            keep = keep[:, pair_index, None]
            logit = model(x * keep)
            loss = F.binary_cross_entropy_with_logits(logit, y)
            if auxiliary_loss is not None:
                loss = auxiliary_loss(model, loss, logit, flip, keep, mirror, *extra)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(y))
        schedule.step()
        val = metrics(predict(model, tensors["val"], args.batch_size), val_labels)
        val_score = val["balanced_accuracy"]
        if val_score is None:
            raise ValueError("Validation windows must include both attention labels")
        train_loss = (torch.stack(losses).sum() / len(train)).item()
        seconds = time.monotonic() - start
        history.append(dict(epoch=epoch, train_loss=train_loss, val=val, seconds=seconds))
        improved = val_score > best
        if improved:
            best, best_epoch = val_score, epoch
            temporary = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), readout=readout, calibration=calibration,
                            two_scale=two_scale, seed=args.seed, epoch=epoch), temporary)
            temporary.replace(path)
        print(f"{name} epoch {epoch:02d} | loss {train_loss:.4f} | val bal. {val_score:.2%} | {seconds:.1f}s"
              + (" | best" if improved else ""), flush=True)
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return model, dict(readout=readout, calibration=calibration, two_scale=two_scale,
                       parameters=n_params, best_epoch=best_epoch, history=history)


def summarize_predictions(predicted, test):
    per_subject = {subject: metrics(predicted[test.subjects == subject], test.labels[test.subjects == subject])
                   for subject in np.unique(test.subjects)}
    far = test.far_from_press
    return dict(overall=metrics(predicted, test.labels), mean_subject_accuracy=float(np.mean(
                    [result["accuracy"] for result in per_subject.values()])),
                far_from_press=metrics(predicted[far], test.labels[far]), per_subject=per_subject,
                per_mixture={mix: metrics(predicted[test.mixtures == mix], test.labels[test.mixtures == mix])
                             for mix in np.unique(test.mixtures)})


def test_model(model, test_eeg, test, batch_size):
    return summarize_predictions(predict(model, test_eeg, batch_size), test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-windows", type=int, help="Limit windows per split for a smoke run")
    parser.add_argument("--factorial", action="store_true",
                        help="Compare pooling with participant calibration and one-second spectral features")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    print(f"Loading 2 s EEG windows on {device}", flush=True)
    windows, mixtures = load_raw_windows(args.max_windows, args.seed)
    counts = {split: len(data.labels) for split, data in windows.items()}
    print(f"Windows {counts} | mixture counts { {k: len(v) for k, v in mixtures.items()} }", flush=True)

    variants = (("pool", "pool", "global", False), ("gru", "gru", "global", False))
    if args.factorial:
        variants = (("baseline", "pool", "global", False), ("calibration", "pool", "participant", False),
                    ("two_scale", "pool", "global", True), ("both", "pool", "participant", True))
    tensors = {}
    for calibration in dict.fromkeys(variant[2] for variant in variants):
        scaled, global_scale, subject_scales = scale_windows(windows, participant=calibration == "participant")
        tensors[calibration] = {split: torch.from_numpy(data).to(device) for split, data in scaled.items()}
        if args.factorial:
            np.savez(args.out / f"{calibration}_scales.npz", global_scale=global_scale, **subject_scales)

    runs, models = {}, {}
    for name, readout, calibration, two_scale in variants:
        models[name], runs[name] = train_model(name, readout, calibration, two_scale, tensors[calibration],
                                              windows, args, device)
    selected = max(runs, key=lambda name: max(row["val"]["balanced_accuracy"] for row in runs[name]["history"]))
    print(f"Validation selected {selected}", flush=True)
    # All models and checkpoints are fixed before any test labels are scored.
    for name, _, calibration, _ in variants:
        runs[name]["test"] = test_model(models[name], tensors[calibration]["test"], windows["test"], args.batch_size)
        overall = runs[name]["test"]["overall"]
        print(f"{name} TEST | acc {overall['accuracy']:.2%} | balanced {overall['balanced_accuracy']:.2%}",
              flush=True)
    timings = dict(elapsed_seconds=time.monotonic() - start)
    if device.type == "cuda":
        timings["peak_torch_reserved_mib"] = torch.cuda.max_memory_reserved() / (1024 * 1024)
    report = dict(seed=args.seed, window_seconds=WINDOW / EEG_FS, batch_size=args.batch_size,
                  windows=counts, mixtures=mixtures, selected_on_validation=selected, runs=runs, **timings)
    summary = args.out / "summary.json"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(summary)
    print(f"Finished in {timings['elapsed_seconds'] / 60:.1f} min | {summary}", flush=True)


if __name__ == "__main__":
    main()
