"""Compare fixed and adaptive blends of recent EEG and frozen endpoint scores."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.Encoder_NODE.config import CACHE_DIR
from src.direction_aad.benchmark import write_json
from src.direction_aad.confidence_switch import Rule, apply_rule, load_replay
from src.direction_aad.data import Windows
from src.direction_aad.endpoint_switch import STARTS, event_counts, make_targets, summarize
from src.direction_aad.sampling_experiment import load_trials
from src.direction_aad.train import metrics


BASELINE = "confidence_and_switch"
MODELS = (BASELINE, "fixed_blend", "learned_gate")
FIXED_WEIGHTS = (0.15, 0.3, 0.45, 0.6, 0.75)
MARGIN_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
RECENT_C = 0.01
GATE_L2 = 0.01
GATE_FEATURES = ("endpoint_margin", "recent_margin", "switch_logit", "direction_disagreement")


def blend(endpoint, recent, weight):
    return (1 - weight) * endpoint + weight * recent


def gate_features(endpoint, recent, switch):
    return np.stack((np.abs(endpoint), np.abs(recent), switch, (endpoint >= 0) != (recent >= 0)), axis=-1)


def linear_score(features, model):
    scaled = (features - model["mean"]) / model["scale"]
    return scaled @ model["weights"] + model["bias"]


def fit_recent(recent_features, labels):
    """Fit an independent direction score from the latest one second of EEG."""
    scaler = StandardScaler().fit(recent_features)
    head = LogisticRegression(C=RECENT_C, max_iter=250).fit(scaler.transform(recent_features), labels)
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                weights=head.coef_[0].tolist(), bias=float(head.intercept_[0]))


def fit_gate(features, endpoint, recent, labels):
    """Learn a scalar recent-EEG weight by minimizing the blended direction loss."""
    scaler = StandardScaler().fit(features)
    x = scaler.transform(features).astype(np.float64)
    difference = recent - endpoint

    def loss(params):
        bias, weights = params[0], params[1:]
        recent_weight = expit(x @ weights + bias)
        logits = endpoint + recent_weight * difference
        direction_loss = np.mean(np.logaddexp(0, logits) - labels * logits)
        penalty = GATE_L2 * (weights @ weights) / 2
        slope = (expit(logits) - labels) * difference * recent_weight * (1 - recent_weight)
        gradient = np.r_[slope.mean(), (slope @ x) / len(x) + GATE_L2 * weights]
        return direction_loss + penalty, gradient

    initial = np.r_[-1.0, np.zeros(x.shape[1])]
    result = minimize(loss, initial, jac=True, method="L-BFGS-B", bounds=[(-5, 5)] * len(initial))
    if not result.success:
        raise RuntimeError(f"Recent-EEG gate optimizer failed: {result.message}")
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                weights=result.x[1:].tolist(), bias=float(result.x[0]))


def validation_stats(pred, labels, subject_rows, subject_totals, events):
    known = labels >= 0
    correct = np.bincount(subject_rows, weights=(pred[known] == labels[known]),
                          minlength=len(subject_totals))
    counts = event_counts(pred, labels, events)
    matched = len(counts["delays"])
    return dict(mean_subject_accuracy=float((correct / subject_totals).mean()),
                false_switches=counts["n_pred"] - matched,
                false_switches_per_trial=(counts["n_pred"] - matched) / counts["n_trials"],
                switch_recall=matched / max(counts["n_true"], 1))


def select_blends(endpoint, recent, gate_weight, switch, labels, subjects, events, baseline_rule):
    known = labels >= 0
    subject_rows = np.unique(np.broadcast_to(subjects[:, None], labels.shape)[known], return_inverse=True)[1]
    subject_totals = np.bincount(subject_rows)

    def evaluate(proposed, rule):
        pred = apply_rule(proposed, rule, switch)
        return validation_stats(pred, labels, subject_rows, subject_totals, events)

    baseline = evaluate(endpoint, baseline_rule)
    choices = {BASELINE: dict(rule=asdict(baseline_rule), **baseline)}
    candidates = {"fixed_blend": FIXED_WEIGHTS, "learned_gate": (gate_weight,)}
    for model, weights in candidates.items():
        best = None
        for weight in weights:
            proposed = blend(endpoint, recent, weight)
            for factor in MARGIN_SCALES:
                rule = replace(baseline_rule, strong_margin=baseline_rule.strong_margin * factor,
                               cued_margin=baseline_rule.cued_margin * factor)
                scores = evaluate(proposed, rule)
                excess = max(scores["false_switches"] - baseline["false_switches"], 0)
                rank = (-excess, scores["mean_subject_accuracy"], scores["switch_recall"], -scores["false_switches"])
                if best is None or rank > best:
                    best = rank
                    chosen_weight = float(weight) if model == "fixed_blend" else None
                    choices[model] = dict(rule=asdict(rule), margin_scale=factor, weight=chosen_weight, **scores)
    return choices


def run_fold(endpoint_root, reference, parent, name, fold, signals, targets, subjects, mixtures, recent_bandpower):
    trials = {split: np.flatnonzero(np.isin(mixtures, fold[split])) for split in ("train", "val", "test")}
    train, val, test = (trials[split] for split in ("train", "val", "test"))
    if len(np.unique(np.r_[train, val, test])) != sum(map(len, trials.values())):
        raise ValueError("Training, validation and test trial sets must be disjoint")
    (endpoint, switch), recent_features = load_replay(endpoint_root, parent, name, signals, np.arange(len(signals)),
                                                     recent_bandpower=recent_bandpower)
    recent_features = recent_features.cpu().numpy().reshape(*endpoint.shape, -1)

    label_train = targets.direction[train]
    known_train = label_train >= 0
    y_train = label_train[known_train]
    recent_head = fit_recent(recent_features[train][known_train], y_train)
    recent = linear_score(recent_features, recent_head)
    features = gate_features(endpoint, recent, switch)
    gate = fit_gate(features[train][known_train], endpoint[train][known_train], recent[train][known_train], y_train)
    gate_weight = expit(linear_score(features, gate))

    baseline_rule = Rule(**reference["validation"][BASELINE]["rule"])
    choices = select_blends(endpoint[val], recent[val], gate_weight[val], switch[val], targets.direction[val],
                            subjects[val], [targets.events[i] for i in val], baseline_rule)
    labels = targets.direction[test]
    known = labels >= 0
    rows = test[:, None] * len(STARTS) + np.arange(len(STARTS))
    events = [targets.events[i] for i in test]
    old = reference["models"][BASELINE]
    np.testing.assert_array_equal(rows[known], old["test_rows"])
    proposals = {BASELINE: endpoint[test],
                 "fixed_blend": blend(endpoint[test], recent[test], choices["fixed_blend"]["weight"]),
                 "learned_gate": blend(endpoint[test], recent[test], gate_weight[test])}
    results = {}
    for model, proposed in proposals.items():
        choice = choices[model]
        pred = apply_rule(proposed, Rule(**choice["rule"]), switch[test])
        if model == BASELINE:
            np.testing.assert_array_equal(pred[known], old["predictions"])
        results[model] = dict(test_rows=rows[known].tolist(), predictions=pred[known].tolist(),
                              events={str(step): event_counts(pred, labels, events, step) for step in (1, 2)})
        rate = choice["false_switches_per_trial"]
        print(f"{name} {model} | validation accuracy {choice['mean_subject_accuracy']:.2%} | "
              f"false switches {rate:.2f}/trial", flush=True)
    val_labels = targets.direction[val]
    known_val = val_labels >= 0
    diagnostics = dict(recent_only_validation=metrics(recent[val][known_val] >= 0, val_labels[known_val]),
                       recent_only_test=metrics(recent[test][known] >= 0, labels[known]),
                       gate_weight_test_quantiles=np.quantile(gate_weight[test][known], [0.1, 0.5, 0.9]).tolist())
    return dict(models=results, validation=choices, recent_head=recent_head, gate=gate, diagnostics=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confidence-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recent-bandpower", action="store_true",
                        help="Append signed left/right band powers from the latest one-second crop")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required to replay the frozen encoder")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True

    confidence = json.loads((args.confidence_run / "manifest.json").read_text())
    reference_summary = json.loads((args.confidence_run / "summary.json").read_text())
    endpoint_root = Path(confidence["endpoint_run"])
    parent = json.loads((endpoint_root / "manifest.json").read_text())["teacher"]
    if reference_summary["completed_folds"] != len(parent["folds"]):
        parser.error("All confidence-rule folds must be complete")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = dict(confidence_run=str(args.confidence_run.resolve()), endpoint_run=str(endpoint_root.resolve()),
                    models=list(MODELS), update_seconds=1, fixed_weights=list(FIXED_WEIGHTS),
                    margin_scales=list(MARGIN_SCALES), recent_c=RECENT_C, gate_l2=GATE_L2,
                    gate_features=list(GATE_FEATURES),
                    selection="Validation mean participant accuracy within baseline false switch count, "
                    "or smallest excess when the count cannot be matched")
    if args.recent_bandpower:
        manifest["recent_features"] = "waveform and mirrored-pair band power"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error("Output directory already contains a run with different settings")
    write_json(manifest_path, manifest)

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
    results, choices, diagnostics = [], [], []
    for i, fold in enumerate(parent["folds"], start=1):
        name = f"fold_{i:02d}"
        file = args.out / f"{name}.json"
        if file.exists():
            output = json.loads(file.read_text())
        else:
            print(f"{name}: replaying the frozen models and fitting recent-EEG heads", flush=True)
            reference = json.loads((args.confidence_run / f"{name}.json").read_text())
            output = run_fold(endpoint_root, reference, parent, name, fold, signals, targets, subjects, mixtures,
                              args.recent_bandpower)
            write_json(file, output)
        results.append(output["models"])
        choices.append(output["validation"])
        diagnostics.append(output["diagnostics"])
    summary, n = summarize(results, windows, targets, models=MODELS, paired_baseline=BASELINE)
    if n != reference_summary["n_test"]:
        raise ValueError("Expected exactly one prediction per labeled held-out update")
    write_json(args.out / "summary.json", dict(completed_folds=len(results), expected_folds=len(parent["folds"]),
               n_test=n, models=summary, validation_choices=choices, diagnostics=diagnostics,
               elapsed_seconds=time.monotonic() - start, peak_reserved_gpu_mib=torch.cuda.max_memory_reserved() / 2**20))
    print(f"Completed {len(results)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
