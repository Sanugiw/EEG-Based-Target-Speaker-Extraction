"""
Decision layers on the trained encoders - no training, ~1 min per fold.

For every fold it rebuilds train_sgad.py's split, loads
    checkpoints/sgad/<run>_fold<k>_encoders.pt   (EEG encoder + speech projection)
    checkpoints/sgad/<run>_fold<k>_sgad.pt       (the paper's SGAD layer, for comparison; skipped if missing)
with <run> = <encoder>_<protocol>_<speech>[_w<window>s], computes the evidence delta_t on the validation and test
streams once, and compares on that same evidence:
    HSMM            the default decision layer (sgad_hsmm.py), causal; outputs P(right) per window
    HSMM lag 1 / 2 s  the same, deciding 1 / 2 s late (fixed-lag smoother)
    HMM             constant switch hazard (no duration prior)
    SGAD (paper), WD / PBD / EBD baselines (K, alpha chosen on validation)
HSMM / HMM: dwell prior from the training streams' labels, evidence model and tau from the validation streams.

Per protocol (mean over folds): accuracy (+- std over folds), switch F1, false switches per trial, all predicted
switches per trial, switch delay, ECE of P(right); per-subject HSMM accuracy. Written to
results/sgad/decision_layers_<encoder>_<speech>[_w<window>s].{md,json}.

    python src/sgad/evaluate_sgad.py                         # fctnet, Mel, LOTO and LOAO
    python src/sgad/evaluate_sgad.py --protocols loao --folds 0
    python src/sgad/evaluate_sgad.py --speech w2v --window_sec 2
"""

import argparse
import json
import os

import numpy as np
import torch

import sgad_config as cfg
from sgad_data import EEGStore, WindowIndex, assign_splits, build_streams, load_cache, n_folds
from sgad_encoders import MatchModel
from sgad_hsmm import run_layers
from sgad_metrics import evaluate
from sgad_model import SGAD
from train_sgad import per_stream, run_baselines, run_windows, sgad_predict

ORDER = ["HSMM", "HSMM lag 1 s", "HSMM lag 2 s", "HMM", "SGAD (paper)", "EBD", "PBD", "WD"]


def fold_evidence(encoder, prefix, protocol, fold, win, streams_all, speech, device):
    """-> training streams (labels only), {"val"/"test"[/"test_losao"]: per-stream evidence items}."""
    streams = [dict(s) for s in streams_all]
    assign_splits(streams, protocol, fold, cfg)
    keys = ["val", "test"] + (["test_losao"] if protocol == "si" else [])
    parts = {k: [s for s in streams if s["split"] == k] for k in keys}
    store = EEGStore(cfg.CACHE_DIR, [s for k in keys for s in parts[k]], speech, win, device)
    model = MatchModel(encoder, store.n_bands, store.n_ch, store.speech_dim, cfg.D_MODEL).to(device)
    model.load_state_dict(torch.load(os.path.join(cfg.CHECKPOINT_DIR, f"{prefix}_fold{fold}_encoders.pt"),
                                     map_location=device, weights_only=True))
    items = {}
    for k in keys:
        idx = WindowIndex(store, parts[k])
        items[k] = per_stream(parts[k], idx, *run_windows(model, store, idx), cfg.STATE_R_SEC)
        for it, s in zip(items[k], parts[k]):
            it.update(trial=s["trial"], code=s["code"], starts=s["starts"])
    del store, model
    torch.cuda.empty_cache()
    return [s for s in streams if s["split"] == "train"], items


def compare(train, items, sgad_path, W, step_sec, device):
    tests = {k: v for k, v in items.items() if k != "val"}
    res = run_layers(train, items["val"], tests, step_sec, cfg.SWITCH_TOL_SEC)
    if os.path.exists(sgad_path):
        sgad = SGAD(cfg.D_MODEL, cfg.D_K, W, cfg.G_MIN, cfg.G_MAX).to(device)
        sgad.load_state_dict(torch.load(sgad_path, map_location=device, weights_only=True))
        res["SGAD (paper)"] = {"params": {"W": W}}
        for k, its in tests.items():
            res["SGAD (paper)"][k] = evaluate([(it["y"], p, it["t"], it["subj"])
                                               for it, p in zip(its, sgad_predict(sgad, its, device))],
                                              cfg.SWITCH_TOL_SEC)
    for k, its in tests.items():
        for name, r in run_baselines(items["val"], its).items():
            res.setdefault(name, {"params": {"param": r["param"]}})[k] = r["test"]
    return res


def table(title, folds, key):
    """folds: list of (fold, res) -> markdown lines (mean over folds)."""
    n_gt = np.mean([r["HSMM"][key]["n_gt"] / r["HSMM"][key]["n_streams"] for _, r in folds])
    lines = [f"### {title} ({len(folds)} fold(s); true switches per trial {n_gt:.1f})", "",
             "| Decision layer | Accuracy | Sw-F1 | False switches / trial | Switches / trial | Delay (s) | ECE |",
             "|---|---|---|---|---|---|---|"]
    for name in ORDER:
        rs = [r[name][key] for _, r in folds if name in r]
        if len(rs) != len(folds):
            continue
        m = lambda f: np.mean([x.get(f, np.nan) for x in rs])
        acc = np.array([x["acc"] for x in rs]) * 100
        ece = "–" if np.isnan(m("ece")) else f"{m('ece'):.3f}"
        b = "**" if name == "HSMM" else ""
        lines.append(f"| {b}{name}{b} | {b}{acc.mean():.1f} ± {acc.std():.1f}%{b} | {m('sw_f1'):.3f} | "
                     f"{b}{m('fs_per_trial'):.1f}{b} | {m('sw_per_trial'):.1f} | {m('sdl'):.2f} | {ece} |")
    subj = {}
    for _, r in folds:
        for s, a in r["HSMM"][key]["per_subject_acc"].items():
            subj.setdefault(s, []).append(a)
    lines += ["", "HSMM accuracy per subject: " + "  ".join(
        f"{s}:{100 * np.mean(v):.1f}" for s, v in sorted(subj.items(), key=lambda x: int(x[0][1:]))), ""]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["fctnet", "cnnt", "cnnt_lite"], default="fctnet")
    ap.add_argument("--protocols", nargs="+", choices=["loto", "loao", "si"], default=["loto", "loao"])
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="default: every trained fold")
    ap.add_argument("--speech", choices=["mel", "w2v"], default="mel", help="speech features the run was trained on")
    ap.add_argument("--window_sec", type=float, default=cfg.WINDOW_SEC)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    speech_file = cfg.SPEECH_FILE if args.speech == "mel" else cfg.SPEECH_FILE_W2V
    tag = cfg.run_tag(speech_file, args.window_sec)
    win, step = int(round(args.window_sec * cfg.FS)), max(1, int(round(cfg.STEP_SEC * cfg.FS)))
    meta, speech = load_cache(cfg.CACHE_DIR, speech_file)
    streams = build_streams(meta, speech, cfg.SUBJECTS, win, step)

    lines, out = [f"## Decision layers on the same frozen evidence ({args.encoder}, {tag})", ""], {}
    for protocol in args.protocols:
        prefix = f"{args.encoder}_{protocol}_{tag}"
        path = os.path.join(cfg.RESULTS_DIR, f"{prefix}.json")
        if not os.path.exists(path):
            print(f"[skip] {path} not found - train it first: python src/sgad/train_sgad.py --encoder "
                  f"{args.encoder} --protocol {protocol}")
            continue
        with open(path) as fh:
            trained = {f["fold"]: f for f in json.load(fh)["folds"]}
        results = []
        for f in (args.folds if args.folds is not None else sorted(trained)):
            if f not in trained or f >= n_folds(protocol, cfg):
                print(f"[skip] {protocol} fold {f}: not trained")
                continue
            W = trained[f].get("SGAD_W", trained[f].get("hyperparameters", {}).get("SGAD_W"))
            print(f"evaluating {prefix} fold {f} ...", flush=True)
            train, items = fold_evidence(args.encoder, prefix, protocol, f, win, streams, speech, device)
            res = compare(train, items, os.path.join(cfg.CHECKPOINT_DIR, f"{prefix}_fold{f}_sgad.pt"), W,
                          step / cfg.FS, device)
            results.append((f, res))
            print(f"  HSMM {100 * res['HSMM']['test']['acc']:.2f}% | false switches / trial "
                  f"{res['HSMM']['test']['fs_per_trial']:.1f} | tau {res['HSMM']['params']['tau']}", flush=True)
        if not results:
            continue
        out[protocol] = {f: r for f, r in results}
        names = [("test", "LOSO" if protocol == "si" else protocol.upper())]
        if protocol == "si":
            names.append(("test_losao", "LOSAO"))
        for key, title in names:
            lines += table(title, results, key)

    if out:
        text = "\n".join(lines)
        print("\n" + text)
        base = os.path.join(cfg.RESULTS_DIR, f"decision_layers_{args.encoder}_{tag}")
        with open(base + ".md", "w") as fh:
            fh.write(text + "\n")
        with open(base + ".json", "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        print(f"Saved {base}.md / .json")


if __name__ == "__main__":
    main()
