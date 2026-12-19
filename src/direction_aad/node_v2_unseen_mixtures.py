"""Test the fixed half-second NODE_V2 score average on held-out mixtures."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.Encoder_NODE.config import CACHE_DIR
from src.NODE_V2.config import FRONTAL_IDX
from src.direction_aad import endpoint_switch, node_v2_trial
from src.direction_aad.benchmark import write_json
from src.direction_aad.data import Windows
from src.direction_aad.node_endpoint_blend import summarize
from src.direction_aad.sampling_experiment import load_trials


NODE = "node_v2_ear"
SHORT = "node_half_second"
REFERENCE = "confidence_and_switch"
MASKED = "node_half_second_front_masked"
MODELS = (NODE, SHORT, REFERENCE, MASKED)
NO_ADAPTER = "node_no_adapter"
NO_ADAPTER_SHORT = "node_half_second_no_adapter"
ABLATION_MODELS = (SHORT, NO_ADAPTER_SHORT, NODE, NO_ADAPTER, REFERENCE)


def run_fold(folder, scale_folder, reference, fold, signals, subjects, frame_labels, targets, args):
    device = torch.device("cuda")
    scale = torch.from_numpy(np.load(scale_folder / "channel_scales.npy")).to(device)
    names, indices = np.unique(subjects, return_inverse=True)
    subject_ids = torch.from_numpy(indices)
    ablation = args.ablate_adapter_against
    torch.manual_seed(args.seed)
    model = node_v2_trial.NodeEarDecoder(len(names), with_adapter=ablation is None).to(device)
    rows = {split: torch.from_numpy(ids) for split, ids in fold.items()}
    scores = json.loads(reference.read_text())["models"][REFERENCE]
    test = fold["test"]
    labels = targets.direction[test]
    known = labels >= 0
    test_rows = test[:, None] * len(endpoint_switch.STARTS) + np.arange(len(endpoint_switch.STARTS))
    np.testing.assert_array_equal(scores["test_rows"], test_rows[known])
    checkpoint = folder / "ear.pt"
    fit_path = folder / "fit.json"
    print(f"{folder.name}: computing NODE_V2 band powers", flush=True)
    lateral = node_v2_trial.cache_lateralization(signals, scale, model.ear)
    if fit_path.is_file():
        fit = json.loads(fit_path.read_text())
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
    else:
        fit = node_v2_trial.train_ear(model, signals, lateral, subject_ids, scale, frame_labels,
                                      targets, rows, checkpoint, args)
        write_json(fit_path, fit)

    long_name, short_name = (NODE, SHORT) if ablation is None else (NO_ADAPTER, NO_ADAPTER_SHORT)
    predictions = {name: node_v2_trial.predict(model, signals, lateral, subject_ids, scale, rows["test"],
                                               args.eval_batch_size, pool_seconds=seconds) >= 0
                   for name, seconds in ((long_name, 2.0), (short_name, 0.5))}
    del lateral

    events = [targets.events[i] for i in test]
    models = {REFERENCE: scores}
    if ablation is None:
        # This sensitivity check changes the inputs at evaluation time.
        masked = signals[rows["test"]]
        masked[..., FRONTAL_IDX] = 0
        masked_lat = node_v2_trial.cache_lateralization(masked, scale, model.ear)
        predictions[MASKED] = node_v2_trial.predict(
            model, masked, masked_lat, subject_ids[rows["test"]], scale, torch.arange(len(test)),
            args.eval_batch_size, pool_seconds=0.5) >= 0
    else:
        reference_models = json.loads((ablation / folder.name / "results.json").read_text())["models"]
        for name in (NODE, SHORT):
            np.testing.assert_array_equal(reference_models[name]["test_rows"], test_rows[known])
            models[name] = reference_models[name]
    fit["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for name, pred in predictions.items():
        models[name] = dict(test_rows=test_rows[known].tolist(), predictions=pred[known].tolist(),
                            events={str(step): endpoint_switch.event_counts(pred, labels, events, step)
                                    for step in (1, 2)})
    return dict(models=models, fit=fit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouped", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--ablate-adapter-against", type=Path,
                        help="Retrain without the participant adapter and compare with this completed NODE_V2 run")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the five-fold retraining")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    started = time.monotonic()
    group_folds = json.loads((args.grouped / "manifest.json").read_text())["folds"]
    prior = json.loads((args.baseline / "summary.json").read_text())
    if prior["completed_folds"] != len(group_folds):
        parser.error("The mixture-disjoint reference must contain all folds")
    ablation = args.ablate_adapter_against
    model_names = ABLATION_MODELS if ablation is not None else MODELS
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(grouped=str(args.grouped.resolve()), baseline=str(args.baseline.resolve()),
                    folds=group_folds, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                    eval_batch_size=args.eval_batch_size, models=list(model_names), pooling_seconds=[0.5, 2.0],
                    checkpoint_selection_pool_seconds=2, first_output_seconds=2, output_interval_seconds=1,
                    normalization="same fold training-only channel scales as the mixture-disjoint benchmark",
                    frontal_channels_zeroed=FRONTAL_IDX)
    if ablation is not None:
        matched = json.loads((ablation / "manifest.json").read_text())
        completed = json.loads((ablation / "summary.json").read_text())
        keys = ("grouped", "folds", "seed", "epochs", "batch_size", "eval_batch_size",
                "checkpoint_selection_pool_seconds", "pooling_seconds", "normalization")
        if (completed["completed_folds"] != len(group_folds) or
                any(manifest[key] != matched.get(key) for key in keys) or "adapter_reference" in matched):
            parser.error("The adapter reference must use the original architecture and identical folds and settings")
        manifest.update(adapter_reference=str(ablation.resolve()), frontal_channels_zeroed=[])
    path = args.out / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        parser.error("The output directory contains different settings")
    write_json(path, manifest)

    recordings = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, index = load_trials(recordings, torch.device("cpu"))
    recordings.sort(key=lambda row: index[row["subject"], row["trial"]])
    subjects = np.array([row["subject"] for row in recordings])
    mixtures = np.array([row["mix_file"] for row in recordings])
    targets = endpoint_switch.make_targets(recordings)
    frame_labels = np.full((len(recordings), signals.shape[1]), -1, dtype=np.int8)
    for i, recording in enumerate(recordings):
        for start, end, side in recording["segments"]:
            frame_labels[i, start:end] = side
    frame_labels = torch.from_numpy(frame_labels[:, 1::2].copy()).float()
    labels = targets.direction.ravel()
    count = len(endpoint_switch.STARTS)
    windows = Windows(np.empty((len(labels), 0, 0)), labels, np.repeat(subjects, count),
                      np.repeat(mixtures, count), targets.far_from_press.ravel())
    results = []
    for i, groups in enumerate(group_folds, 1):
        fold = {split: np.flatnonzero(np.isin(mixtures, ids)) for split, ids in groups.items()}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(fold.values()))), np.arange(len(signals)))
        name = f"fold_{i:02d}"
        folder = args.out / name
        folder.mkdir(exist_ok=True)
        report = folder / "results.json"
        if report.is_file():
            output = json.loads(report.read_text())
        else:
            print(f"{name}: {len(fold['train'])} train / {len(fold['val'])} val / {len(fold['test'])} test recordings",
                  flush=True)
            output = run_fold(folder, args.grouped / name, args.baseline / f"{name}.json", fold,
                              signals, subjects, frame_labels, targets, args)
            write_json(report, output)
        results.append(output["models"])
        paired_baseline = SHORT if ablation is not None else NODE
        summary, n, n_2s = summarize(results, windows, targets, model_names, paired_baseline=paired_baseline)
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=prior["completed_folds"],
                   n_test=n, n_test_2s=n_2s, models=summary, elapsed_seconds=time.monotonic()-started,
                   peak_reserved_gpu_mib=torch.cuda.max_memory_reserved() / 2**20))
        print(f"{i}/{prior['completed_folds']} folds | " + " | ".join(
            f"{model} {stats['two_second_cadence']['mean_subject_accuracy']:.2%}"
            for model, stats in summary.items()), flush=True)
    if n != prior["n_test"]:
        raise ValueError("Completed run scored a different number of updates from the reference")
    print(f"Completed {len(results)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
