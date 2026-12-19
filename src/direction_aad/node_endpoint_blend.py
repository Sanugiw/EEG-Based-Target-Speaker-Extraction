"""Replay NODE_V2 and endpoint checkpoints to test causal score fusion and pooling."""

import argparse
import json
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.Encoder_NODE.config import CACHE_DIR
from src.direction_aad import endpoint_switch, node_v2_trial, train
from src.direction_aad.benchmark import collect_out_of_fold, take, write_json
from src.direction_aad.confidence_switch import Rule, apply_rule
from src.direction_aad.data import Windows
from src.direction_aad.recent_gate import blend, validation_stats
from src.direction_aad.sampling_experiment import load_trials


NODE = "node_v2_ear"
ENDPOINT = "confidence_and_switch"
MODELS = (NODE, ENDPOINT, "fixed_blend", "switch_blend", "node_half_second", "node_one_second", "adaptive_pool")
UPDATES = len(endpoint_switch.STARTS)
POOLS = (0.5, 1.0, 2.0)
WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SWITCH_THRESHOLDS = (-0.5, 0.0, 0.5, 1.0, 1.5)
SWITCH_WEIGHTS = (0.6, 0.8, 1.0)
ENDPOINT_MARGINS = (0.25, 0.75)
FALSE_SWITCH_SLACK = 0.25


@dataclass
class Scores:
    node: dict
    endpoint: np.ndarray
    switch: np.ndarray

    def rows(self, rows):
        return Scores({seconds: logits[rows] for seconds, logits in self.node.items()},
                      self.endpoint[rows], self.switch[rows])


def pool_to_endpoints(logits, seconds):
    """Align all trailing means to the same first update at two seconds."""
    frames = int(seconds * node_v2_trial.FRAMES)
    aligned = logits[:, node_v2_trial.WINDOW - frames:]
    return F.avg_pool1d(aligned[:, None], frames, node_v2_trial.FRAMES)[:, 0]


@torch.no_grad()
def replay(signals, subject_ids, scale, node_folder, reference, n_subjects, eval_batch_size):
    device = signals.device
    node = node_v2_trial.NodeEarDecoder(n_subjects).to(device).eval()
    node.load_state_dict(torch.load(node_folder / "ear.pt", map_location=device, weights_only=True)["model"])
    ear = {seconds: [] for seconds in POOLS}
    for rows in torch.arange(len(signals), device=device).split(eval_batch_size):
        eeg = signals[rows]
        # Match the original replay's fp16 storage of band powers.
        lateral = node_v2_trial.cache_lateralization(eeg, scale, node.ear)
        logits = node(node_v2_trial.normalize(eeg, scale), lateral.float(), subject_ids[rows])
        for seconds, scores in ear.items():
            scores.append(pool_to_endpoints(logits, seconds).cpu().numpy())
    node_scores = {seconds: np.concatenate(parts) for seconds, parts in ear.items()}
    del node

    encoder = train.DirectionDecoder("pool", two_scale=True).to(device).eval()
    encoder.load_state_dict(torch.load(reference / "backbone.pt", map_location=device, weights_only=True)["model"])
    inputs = endpoint_switch.encode_updates(encoder, signals, scale[None, :, None])
    rows = torch.arange(len(signals) * UPDATES, device=device)
    outputs = {}
    for i, name in enumerate(("direction", "switch")):
        model = endpoint_switch.EndpointDecoder(encoder.head[-1]).to(device).eval()
        model.load_state_dict(torch.load(reference / f"{name}.pt", map_location=device, weights_only=True)["model"])
        logits = endpoint_switch.predict(model, inputs, rows)[i]
        outputs[name] = logits.cpu().numpy().reshape(len(signals), UPDATES)
    return Scores(node_scores, outputs["direction"], outputs["switch"])


def combine(scores, arm, settings, scales):
    node, endpoint = scores.node[2.0], scores.endpoint
    if arm == "adaptive_pool":
        return np.where(scores.switch >= settings["cue"], scores.node[settings["seconds"]], node) >= 0

    node, endpoint = node / scales["node"], endpoint / scales["endpoint"]
    weight = settings["weight"]
    if arm == "switch_blend":
        direction_disagrees = (node >= 0) != (endpoint >= 0)
        use_cue = direction_disagrees & (scores.switch >= settings["cue"]) & (np.abs(endpoint) >= settings["margin"])
        weight = np.where(use_cue, settings["switch_weight"], weight)
    return blend(node, endpoint, weight) >= 0


def fit_rules(scores, labels, subjects, events):
    known = labels >= 0
    pooled_subjects = np.broadcast_to(subjects[:, None], labels.shape)
    ids = np.unique(pooled_subjects[known], return_inverse=True)[1]
    totals = np.bincount(ids)
    mask_2s = known[:, ::2]
    ids_2s = np.unique(pooled_subjects[:, ::2][mask_2s], return_inverse=True)[1]
    totals_2s = np.bincount(ids_2s)

    def evaluate(prediction):
        result = validation_stats(prediction, labels, ids, totals, events)
        correct = (prediction[:, ::2] == labels[:, ::2])[mask_2s]
        count = np.bincount(ids_2s, weights=correct, minlength=len(totals_2s))
        result["accuracy_2s"] = float((count / totals_2s).mean())
        return result

    baseline = evaluate(scores.node[2.0] >= 0)
    budget = baseline["false_switches_per_trial"] + FALSE_SWITCH_SLACK
    scales = {name: max(float(np.quantile(np.abs(x[known]), 0.75)), 1e-6)
              for name, x in (("node", scores.node[2.0]), ("endpoint", scores.endpoint))}

    def select(arm, candidates):
        best, choice = None, None
        for settings in candidates:
            stats = evaluate(combine(scores, arm, settings, scales))
            over = max(stats["false_switches_per_trial"] - budget, 0)
            rank = (-over, stats["accuracy_2s"], stats["switch_recall"], -stats["false_switches_per_trial"])
            if best is None or rank > best:
                best, choice = rank, dict(settings=settings, **stats)
        return choice

    fixed = select("fixed_blend", (dict(weight=w) for w in WEIGHTS))
    base_weights = sorted({0.0, 0.2, 0.4, fixed["settings"]["weight"]})
    switched = select("switch_blend", (dict(weight=w, switch_weight=sw, cue=cue, margin=m)
                      for w, sw, cue, m in product(base_weights, SWITCH_WEIGHTS, SWITCH_THRESHOLDS, ENDPOINT_MARGINS)
                      if sw > w))
    adaptive = select("adaptive_pool", (dict(seconds=s, cue=c) for s, c in product(POOLS[:-1], SWITCH_THRESHOLDS)))
    return dict(scales=scales, node_baseline=baseline, false_switch_budget=budget,
                fixed_blend=fixed, switch_blend=switched, adaptive_pool=adaptive)


def run_fold(reference, node_folder, signals, trial_subjects, targets, fold, device, n_subjects, batch_size):
    val, test = fold["val"], fold["test"]
    joined = np.r_[val, test]
    # Keep the full recording bank on the host. Only replay validation and test EEG on the GPU.
    scale = torch.from_numpy(np.load(reference / "channel_scales.npy")).to(device)
    _, subject_ids = np.unique(trial_subjects, return_inverse=True)
    scores = replay(signals[joined].to(device), torch.from_numpy(subject_ids[joined]).to(device),
                    scale, node_folder, reference, n_subjects, batch_size)
    choices = fit_rules(scores.rows(slice(len(val))), targets.direction[val], trial_subjects[val],
                        [targets.events[i] for i in val])
    held = scores.rows(slice(len(val), None))
    labels = targets.direction[test]
    known = labels >= 0
    rows = test[:, None] * UPDATES + np.arange(UPDATES)
    events = [targets.events[i] for i in test]
    baseline = json.loads((node_folder / "results.json").read_text())["models"]
    endpoint_rule = json.loads((reference / "results.json").read_text())["validation"]["rule"]
    predictions = {NODE: held.node[2.0] >= 0, ENDPOINT: apply_rule(held.endpoint, Rule(**endpoint_rule), held.switch),
                   "node_half_second": held.node[0.5] >= 0, "node_one_second": held.node[1.0] >= 0}
    for arm in ("fixed_blend", "switch_blend", "adaptive_pool"):
        predictions[arm] = combine(held, arm, choices[arm]["settings"], choices["scales"])
    disagreements = {}
    for name in (NODE, ENDPOINT):
        np.testing.assert_array_equal(rows[known], baseline[name]["test_rows"])
        disagreements[name] = int(np.count_nonzero(predictions[name][known] != baseline[name]["predictions"]))
        if disagreements[name] > 1:
            raise ValueError(f"{name} replay differs from its saved predictions on {disagreements[name]} updates")
    models = {name: dict(test_rows=rows[known].tolist(), predictions=pred[known].tolist(),
                         events={str(step): endpoint_switch.event_counts(pred, labels, events, step) for step in (1, 2)})
              for name, pred in predictions.items()}
    return dict(models=models, validation=choices, replay_disagreements=disagreements)


def summarize(results, windows, targets, models=MODELS, *, paired_baseline=NODE):
    summary, n = endpoint_switch.summarize(results, windows, targets, models=models, paired_baseline=paired_baseline)
    subsampled = []
    for fold in results:
        arms = {}
        for name, entry in fold.items():
            rows = np.asarray(entry["test_rows"])
            every_two = rows % UPDATES % 2 == 0
            arms[name] = dict(test_rows=rows[every_two], predictions=np.asarray(entry["predictions"])[every_two])
        subsampled.append(arms)
    two_seconds, n_2s = collect_out_of_fold(windows, subsampled, models, paired_baseline=paired_baseline)
    for name, stats in two_seconds.items():
        rows = np.concatenate([fold[name]["test_rows"] for fold in subsampled])
        predictions = np.concatenate([fold[name]["predictions"] for fold in subsampled])
        recent = targets.after_switch.ravel()[rows]
        stats["first_two_seconds_after_switch"] = train.summarize_predictions(predictions[recent],
                                                                             take(windows, rows[recent]))
        summary[name]["two_second_cadence"] = stats
    return summary, n, n_2s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--node-run", type=Path, required=True)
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
    start = time.monotonic()
    source = json.loads((args.reference / "manifest.json").read_text())
    node = json.loads((args.node_run / "manifest.json").read_text())
    prior = json.loads((args.node_run / "summary.json").read_text())
    if source["folds"] != node["folds"] or prior["completed_folds"] != len(source["folds"]):
        parser.error("Completed NODE_V2 checkpoints with the same trial folds are required")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(reference=str(args.reference.resolve()), node_run=str(args.node_run.resolve()),
                    folds=source["folds"], models=list(MODELS), pools=list(POOLS), weights=list(WEIGHTS),
                    cue_thresholds=list(SWITCH_THRESHOLDS), switch_weights=list(SWITCH_WEIGHTS),
                    endpoint_margins=list(ENDPOINT_MARGINS), false_switch_slack=FALSE_SWITCH_SLACK,
                    score_scale="75th percentile of absolute validation logits", selection="2 s participant accuracy",
                    device=args.device, output_interval_seconds=1)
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
    labels = targets.direction.ravel()
    windows = Windows(np.empty((len(labels), 0, 0)), labels, np.repeat(subjects, UPDATES),
                      np.repeat(mixtures, UPDATES), targets.far_from_press.ravel())
    results, validation, disagreements = [], [], []
    for i, membership in enumerate(source["folds"], 1):
        name = f"fold_{i:02d}"
        fold = {split: np.sort([index[tuple(key)] for key in keys]) for split, keys in membership.items()}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(fold.values()))), np.arange(len(signals)))
        file = args.out / f"{name}.json"
        if file.is_file():
            output = json.loads(file.read_text())
        else:
            print(f"{name}: replaying both checkpoints", flush=True)
            output = run_fold(args.reference / name, args.node_run / name, signals, subjects, targets, fold,
                              device, len(np.unique(subjects)), node["eval_batch_size"])
            write_json(file, output)
        results.append(output["models"])
        validation.append(output["validation"])
        disagreements.append(output["replay_disagreements"])
        summary, n, n_2s = summarize(results, windows, targets)
        peak = torch.cuda.max_memory_reserved() / 2**20 if device.type == "cuda" else None
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=len(source["folds"]),
                   n_test=n, n_test_2s=n_2s, models=summary, validation_choices=validation,
                   replay_disagreements=disagreements, elapsed_seconds=time.monotonic()-start, peak_reserved_gpu_mib=peak))
        print(f"{i}/{len(source['folds'])} folds | " + " | ".join(
            f"{model} {stats['two_second_cadence']['mean_subject_accuracy']:.2%}"
            for model, stats in summary.items()), flush=True)
    if n != prior["n_test"]:
        raise ValueError("The completed run scored a different set of updates than the reference")
    print(f"Completed {len(source['folds'])} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
