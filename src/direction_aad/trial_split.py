"""Retrain the streaming direction decoder on reconstructed AASD 80/10/10 trial splits."""

import argparse
import json
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.Encoder_NODE.config import CACHE_DIR
from src.direction_aad import endpoint_switch, train
from src.direction_aad.benchmark import concatenate_windows, take, write_json
from src.direction_aad.confidence_switch import Rule, apply_rule, select_rules
from src.direction_aad.data import Windows, load_raw_windows, scale_windows
from src.direction_aad.sampling_experiment import BATCH_SIZE, RandomCrops, load_trials
from src.direction_aad.teacher_forecast import encode_grid, fit_teacher, grid_coordinates


SPLITS = ("train", "val", "test")
MODELS = ("raw_endpoint", "confidence_and_switch", "independent_endpoint")
FOLDS = 5
UPDATES = len(endpoint_switch.STARTS)
POOL_EPOCHS = 35
ENDPOINT_EPOCHS = 30
PATIENCE = 8


def make_folds(subjects, split_seed):
    """Reserve five disjoint 10% test blocks and pair each with a 10% validation block."""
    rng = np.random.default_rng(split_seed)
    folds = [{split: [] for split in SPLITS} for _ in range(FOLDS)]
    for subject in np.unique(subjects):
        indices = np.flatnonzero(subjects == subject)
        if len(indices) < 2 * FOLDS or len(indices) % (2 * FOLDS):
            raise ValueError(f"Expected ten equal trial blocks for {subject}, got {len(indices)} trials")
        blocks = np.split(rng.permutation(indices), 2 * FOLDS)
        for i, fold in enumerate(folds):
            test, val = blocks[i], blocks[i + FOLDS]
            fold["train"].extend(np.setdiff1d(indices, np.r_[test, val]))
            fold["val"].extend(val)
            fold["test"].extend(test)
    return [{split: np.sort(fold[split]) for split in SPLITS} for fold in folds]


def run_fold(folder, fold, recordings, signals, trial_index, stable, coords, targets, subjects, settings):
    device = signals.device
    by_split = {split: take(stable, np.flatnonzero(np.isin(coords[:, 0], trials)))
                for split, trials in fold.items()}
    coord_split = {split: torch.from_numpy(coords[np.isin(coords[:, 0], trials)]).to(device)
                   for split, trials in fold.items()}
    scaled, scale, _ = scale_windows(by_split)
    tensors = {split: torch.from_numpy(eeg).to(device) for split, eeg in scaled.items()}
    crops = RandomCrops(signals, trial_index, [recordings[i] for i in fold["train"]], scale)
    np.save(folder / "channel_scales.npy", scale)
    args = SimpleNamespace(seed=settings.seed, out=folder, epochs=POOL_EPOCHS, patience=PATIENCE,
                           batch_size=BATCH_SIZE)
    backbone_check = folder / "backbone.json"
    if backbone_check.exists():
        backbone_fit = json.loads(backbone_check.read_text())
        encoder = train.DirectionDecoder("pool", two_scale=True).to(device)
        encoder.load_state_dict(torch.load(folder / "backbone.pt", map_location=device, weights_only=True)["model"])
    else:
        batches = partial(crops.batches, len(by_split["train"].labels), True, np.random.default_rng(settings.seed))
        encoder, backbone_fit = train.train_model("backbone", "pool", "global", True, tensors, by_split, args,
                                                  device, training_batches=batches)
        write_json(backbone_check, backbone_fit)
    encoder.eval().requires_grad_(False)
    del tensors, scaled
    print(f"{folder.name}: fitting history and endpoint readouts", flush=True)
    grid = encode_grid(encoder, signals, crops.scale)
    teacher, _ = fit_teacher(encoder, grid, coord_split, by_split, settings.seed, folder / "teacher.pt")
    del grid
    inputs = endpoint_switch.encode_updates(encoder, signals, crops.scale)
    rows = {split: (trials[:, None] * UPDATES + np.arange(UPDATES)).ravel() for split, trials in fold.items()}
    gpu_rows = {split: torch.from_numpy(ids).to(device) for split, ids in rows.items()}
    scores, fits = {}, {}
    for name, use_switch in (("direction", False), ("switch", True)):
        model, fits[name] = endpoint_switch.fit(inputs, targets, gpu_rows["train"], gpu_rows["val"], teacher,
                                                use_switch, settings.seed, folder / f"{name}.pt", ENDPOINT_EPOCHS)
        scores[name] = {}
        for split in ("val", "test"):
            logits = endpoint_switch.predict(model, inputs, gpu_rows[split])[int(use_switch)]
            scores[name][split] = logits.cpu().numpy().reshape(len(fold[split]), UPDATES)
        if not use_switch:
            # Restrict both the input and the decision state to the current two-second window.
            trial_context, recent = inputs
            independent = torch.zeros_like(trial_context)
            independent[:, -1] = trial_context[:, -1]
            logits, _ = endpoint_switch.predict(model, (independent, recent), gpu_rows["test"])
            reset = logits.cpu().numpy().reshape(len(fold["test"]), UPDATES)
            del independent
    choice = select_rules(scores["direction"]["val"], scores["switch"]["val"],
                          targets.direction[fold["val"]], subjects[fold["val"]])["confidence_and_switch"]
    rule = Rule(**choice["rule"])
    direction, switch = scores["direction"]["test"], scores["switch"]["test"]
    predictions = dict(raw_endpoint=direction >= 0, confidence_and_switch=apply_rule(direction, rule, switch),
                       independent_endpoint=reset >= 0)
    labels = targets.direction[fold["test"]]
    known = labels >= 0
    events = [targets.events[i] for i in fold["test"]]
    models = {name: dict(test_rows=rows["test"][known.ravel()].tolist(), predictions=pred[known].tolist(),
                         events={str(step): endpoint_switch.event_counts(pred, labels, events, step) for step in (1, 2)})
              for name, pred in predictions.items()}
    return dict(models=models, validation=choice, fits=fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--split-seed", type=int, default=1729)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the five-fold training run")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    start = time.monotonic()
    recordings = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, trial_index = load_trials(recordings, device)
    recordings.sort(key=lambda row: trial_index[row["subject"], row["trial"]])
    subjects = np.array([row["subject"] for row in recordings])
    mixtures = np.array([row["mix_file"] for row in recordings])
    folds = make_folds(subjects, args.split_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    keys = [(row["subject"], row["trial"]) for row in recordings]
    manifest = dict(seed=args.seed, split_seed=args.split_seed, models=list(MODELS),
                    fold_design="Per-subject 80/10/10 trial splits with disjoint validation and test blocks across folds",
                    trial_key=["participant", "zero_based_recording_index"], pool_epochs=POOL_EPOCHS,
                    endpoint_epochs=ENDPOINT_EPOCHS, patience=PATIENCE, update_seconds=1,
                    folds=[{split: [list(keys[i]) for i in ids] for split, ids in fold.items()} for fold in folds])
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error("Output directory already contains a run with different settings")
    write_json(manifest_path, manifest)
    targets = endpoint_switch.make_targets(recordings)
    labels = targets.direction.ravel()
    updates = Windows(np.empty((len(labels), 0, 0)), labels, np.repeat(subjects, UPDATES),
                      np.repeat(mixtures, UPDATES), targets.far_from_press.ravel())
    raw, _ = load_raw_windows()
    stable = concatenate_windows(raw.values())
    del raw
    coords = grid_coordinates(recordings, trial_index)
    np.testing.assert_array_equal(stable.labels, coords[:, 2])
    np.testing.assert_array_equal(stable.subjects, subjects[coords[:, 0]])
    np.testing.assert_array_equal(stable.mixtures, mixtures[coords[:, 0]])
    results, validation = [], []
    for i, fold in enumerate(folds, 1):
        folder = args.out / f"fold_{i:02d}"
        folder.mkdir(exist_ok=True)
        report = folder / "results.json"
        if report.exists():
            output = json.loads(report.read_text())
        else:
            print(f"{folder.name}: {len(fold['train'])} train / {len(fold['val'])} val / {len(fold['test'])} test trials",
                  flush=True)
            output = run_fold(folder, fold, recordings, signals, trial_index, stable, coords, targets, subjects, args)
            write_json(report, output)
        results.append(output["models"])
        validation.append(output["validation"])
        summary, n = endpoint_switch.summarize(results, updates, targets, models=MODELS,
                                               paired_baseline="raw_endpoint")
        expected = sum(int((targets.direction[fold["test"]] >= 0).sum()) for fold in folds[:i])
        if n != expected:
            raise ValueError(f"Expected {expected} held-out updates, scored {n}")
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=len(folds), n_test=n,
                   models=summary, validation_choices=validation, elapsed_seconds=time.monotonic() - start,
                   peak_reserved_gpu_mib=torch.cuda.max_memory_reserved() / 2**20))
        gated = summary["confidence_and_switch"]
        accuracy = gated["two_second_cadence"]["mean_subject_accuracy"]
        print(f"{i}/{len(folds)} folds | pooled gated 2 s accuracy {accuracy:.2%}", flush=True)
    print(f"Completed {len(folds)} trial folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
