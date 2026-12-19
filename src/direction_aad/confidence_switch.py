"""Evaluate causal confidence-based switch rules using frozen endpoint decoders."""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch

from src.Encoder_NODE.config import CACHE_DIR
from src.direction_aad.benchmark import write_json
from src.direction_aad.data import Windows
from src.direction_aad.endpoint_switch import (EndpointDecoder, STARTS, encode_updates, event_counts, make_targets,
                                               predict, summarize)
from src.direction_aad.sampling_experiment import load_trials
from src.direction_aad.train import DirectionDecoder


MODELS = ("raw", "confidence", "confidence_and_switch")
MARGINS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
CUE_THRESHOLDS = (0.0, 0.5, 1.0, 1.5, 2.0)
CUE_MARGINS = (0.15, 0.35, 0.65)


@dataclass(frozen=True)
class Rule:
    strong_margin: float
    switch_threshold: float | None = None
    cued_margin: float = 0.0


def apply_rule(scores, rule, switch_scores=None):
    """Emit the previous side while waiting for a second weak, opposing update."""
    raw = scores >= 0
    fast = np.abs(scores) >= rule.strong_margin
    if rule.switch_threshold is not None:
        fast |= (switch_scores >= rule.switch_threshold) & (np.abs(scores) >= rule.cued_margin)

    predictions = np.empty_like(raw)
    predictions[:, 0] = raw[:, 0]
    pending = np.zeros(len(raw), dtype=bool)
    for i in range(1, raw.shape[1]):
        proposed = raw[:, i]
        previous = predictions[:, i - 1]
        oppose = proposed != previous
        accept = oppose & (fast[:, i] | pending)
        predictions[:, i] = np.where(accept, proposed, previous)
        pending = oppose & ~accept
    return predictions


def select_rules(scores, switch_scores, labels, subjects):
    known = labels >= 0
    valid_edges = known[:, 1:] & known[:, :-1]
    _, trial_subject = np.unique(subjects, return_inverse=True)
    obs_subject = np.broadcast_to(trial_subject[:, None], labels.shape)[known]
    n_by_subject = np.bincount(obs_subject)
    scored_subjects = n_by_subject > 0

    def select(candidates):
        best, selected = (-1, 0), None
        for rule in candidates:
            pred = apply_rule(scores, rule, switch_scores)
            correct = np.bincount(obs_subject, weights=(pred[known] == labels[known]), minlength=len(n_by_subject))
            mean_accuracy = float((correct[scored_subjects] / n_by_subject[scored_subjects]).mean())
            flips = int(((pred[:, 1:] != pred[:, :-1]) & valid_edges).sum())
            rank = mean_accuracy, -flips
            if rank > best:
                best = rank
                selected = dict(rule=asdict(rule), validation_mean_subject_accuracy=mean_accuracy,
                                validation_direction_flips=flips)
        return selected

    plain = [Rule(margin) for margin in MARGINS]
    with_cue = [Rule(margin, cue, weak) for margin, cue, weak in product(MARGINS, CUE_THRESHOLDS, CUE_MARGINS)
                if weak < margin]
    return dict(confidence=select(plain), confidence_and_switch=select(with_cue))


def load_replay(original, parent, name, signals, trial_ids, *, recent_bandpower=False):
    device = signals.device
    encoder = DirectionDecoder("pool", two_scale=True).to(device).eval().requires_grad_(False)
    source = Path(parent["source"]) / name
    encoder.load_state_dict(torch.load(source / "both.pt", map_location="cpu", weights_only=True)["model"])
    scale = np.load(Path(parent["benchmark"]) / name / "channel_scales.npy")
    scale = torch.from_numpy(scale)[None, :, None].to(device)
    features = encode_updates(encoder, signals, scale, recent_bandpower=recent_bandpower)
    rows = torch.from_numpy((trial_ids[:, None] * len(STARTS) + np.arange(len(STARTS))).ravel()).to(device)
    scores = []
    for kind, take_switch in (("endpoint_only", False), ("endpoint_switch_head", True)):
        model = EndpointDecoder(encoder.head[-1]).to(device).eval()
        saved = torch.load(original / name / f"{kind}.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        outputs = predict(model, features[:2], rows)
        scores.append(outputs[int(take_switch)].cpu().numpy().reshape(len(trial_ids), len(STARTS)))
    recent = torch.cat(features[1:], dim=-1) if recent_bandpower else features[1]
    return scores, recent


def load_scores(original, parent, name, signals, trial_ids):
    scores, _ = load_replay(original, parent, name, signals, trial_ids)
    return scores


def run_fold(original, parent, name, fold, signals, targets, subjects, mixtures):
    val = np.flatnonzero(np.isin(mixtures, fold["val"]))
    test = np.flatnonzero(np.isin(mixtures, fold["test"]))
    if set(val) & set(test):
        raise ValueError("The validation and test recordings must be separate")
    scores, switches = load_scores(original, parent, name, signals, np.r_[val, test])
    settings = select_rules(scores[:len(val)], switches[:len(val)], targets.direction[val], subjects[val])
    scores, switches = scores[len(val):], switches[len(val):]
    y = targets.direction[test]
    events = [targets.events[i] for i in test]
    rows = (test[:, None] * len(STARTS) + np.arange(len(STARTS))).ravel()
    known = (y >= 0).ravel()
    previous = json.loads((original / name / "results.json").read_text())["endpoint_only"]
    np.testing.assert_array_equal(rows[known], previous["test_rows"])
    predictions = {"raw": scores >= 0}
    for arm, config in settings.items():
        predictions[arm] = apply_rule(scores, Rule(**config["rule"]), switches)
    disagreements = int(np.count_nonzero(predictions["raw"].ravel()[known] != previous["predictions"]))
    results = {}
    for arm, pred in predictions.items():
        results[arm] = dict(test_rows=rows[known].tolist(), predictions=pred.ravel()[known].tolist(),
                            events={str(step): event_counts(pred, y, events, step) for step in (1, 2)})
        if arm in settings:
            print(f"{name} {arm} | selected on validation {settings[arm]['rule']}", flush=True)
    return dict(models=results, validation=settings, raw_disagreements=disagreements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this run")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True

    source = json.loads((args.endpoint_run / "manifest.json").read_text())
    parent = source["teacher"]
    reference = json.loads((args.endpoint_run / "summary.json").read_text())
    if reference["completed_folds"] != len(parent["folds"]):
        parser.error("The endpoint experiment must have all folds completed")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    manifest = dict(endpoint_run=str(args.endpoint_run.resolve()), models=list(MODELS),
                    margins=list(MARGINS), cue_thresholds=list(CUE_THRESHOLDS), cued_margins=list(CUE_MARGINS),
                    update_seconds=1, weak_opposing_updates_required=2, selection="mean participant accuracy on validation")
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error("Output directory already contains a run with different settings")
    write_json(path, manifest)

    start = time.monotonic()
    recordings = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, index = load_trials(recordings, torch.device("cuda"))
    recordings.sort(key=lambda r: index[r["subject"], r["trial"]])
    targets = make_targets(recordings)
    subjects = np.array([r["subject"] for r in recordings])
    mixtures = np.array([r["mix_file"] for r in recordings])
    labels = targets.direction.ravel()
    count = len(STARTS)
    windows = Windows(np.empty((len(labels), 0, 0)), labels, np.repeat(subjects, count), np.repeat(mixtures, count),
                      targets.far_from_press.ravel())
    results, thresholds, disagreements = [], [], []
    for i, fold in enumerate(parent["folds"], start=1):
        name = f"fold_{i:02d}"
        print(f"{name}: replaying saved models", flush=True)
        file = args.out / f"{name}.json"
        if file.exists():
            output = json.loads(file.read_text())
        else:
            output = run_fold(args.endpoint_run, parent, name, fold, signals, targets, subjects, mixtures)
            write_json(file, output)
        results.append(output["models"])
        thresholds.append(output["validation"])
        disagreements.append(output["raw_disagreements"])
        summary, n = summarize(results, windows, targets, models=MODELS, paired_baseline="raw")
        write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=len(parent["folds"]),
                   n_test=n, models=summary, validation_choices=thresholds, raw_disagreements=disagreements,
                   elapsed_seconds=time.monotonic() - start, peak_reserved_gpu_mib=torch.cuda.max_memory_reserved()/2**20))
    if n != reference["n_test"]:
        raise ValueError("Expected exactly one prediction per labeled held-out update")
    print(f"Completed {len(results)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
