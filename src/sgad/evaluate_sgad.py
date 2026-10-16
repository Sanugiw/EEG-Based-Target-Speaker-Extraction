"""
Check SGAD accuracy from already-trained checkpoints - no training, a few minutes per protocol.

For every fold it rebuilds the same split as train_sgad.py, loads
    checkpoints/sgad/<run>_fold<k>_encoders.pt   (EEG encoder + speech projection)
    checkpoints/sgad/<run>_fold<k>_sgad.pt       (SGAD decision layer)
with <run> = <encoder>_<protocol>_<speech>[_w<window>s], reads the selected W, speech features and window from
results/sgad/<run>.json, runs the test streams and prints SGAD accuracy per fold, mean +- std and per subject.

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
from sgad_model import SGAD
from train_sgad import per_stream, run_windows, test_sgad


def evaluate_fold(encoder, name_prefix, protocol, fold, W, win, streams_all, speech, device):
    streams = [dict(s) for s in streams_all]
    assign_splits(streams, protocol, fold, cfg)
    keys = ["test"] + (["test_losao"] if protocol == "si" else [])
    parts = {k: [s for s in streams if s["split"] == k] for k in keys}
    store = EEGStore(cfg.CACHE_DIR, [s for k in keys for s in parts[k]], speech, win, device)

    name = f"{name_prefix}_fold{fold}"
    model = MatchModel(encoder, store.n_bands, store.n_ch, store.speech_dim, cfg.D_MODEL).to(device)
    model.load_state_dict(torch.load(os.path.join(cfg.CHECKPOINT_DIR, f"{name}_encoders.pt"),
                                     map_location=device, weights_only=True))
    sgad = SGAD(cfg.D_MODEL, cfg.D_K, W, cfg.G_MIN, cfg.G_MAX).to(device)
    sgad.load_state_dict(torch.load(os.path.join(cfg.CHECKPOINT_DIR, f"{name}_sgad.pt"),
                                    map_location=device, weights_only=True))

    res = {}
    for k in keys:
        idx = WindowIndex(store, parts[k])
        items = per_stream(parts[k], idx, *run_windows(model, store, idx), cfg.STATE_R_SEC)
        res[k] = test_sgad(items, sgad, device)
    del store
    torch.cuda.empty_cache()
    return res


def report(title, folds):
    accs = np.array([r["acc"] for _, r in folds]) * 100
    print(f"\n=== {title}: SGAD accuracy ===")
    for (f, r), a in zip(folds, accs):
        print(f"  fold {f}: {a:.2f}%  ({r['n_windows']} test windows)")
    print(f"  mean +- std: {accs.mean():.2f} +- {accs.std():.2f} %")
    subj = {}
    for _, r in folds:
        for s, a in r["per_subject_acc"].items():
            subj.setdefault(s, []).append(a)
    print("  per subject: " + "  ".join(f"{s}:{100 * np.mean(v):.1f}"
                                         for s, v in sorted(subj.items(), key=lambda x: int(x[0][1:]))))
    return accs.mean(), accs.std()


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
    win = int(round(args.window_sec * cfg.FS))
    meta, speech = load_cache(cfg.CACHE_DIR, speech_file)
    streams = build_streams(meta, speech, cfg.SUBJECTS, win, max(1, int(round(cfg.STEP_SEC * cfg.FS))))

    table = []
    for protocol in args.protocols:
        prefix = f"{args.encoder}_{protocol}_{cfg.run_tag(speech_file, args.window_sec)}"
        path = os.path.join(cfg.RESULTS_DIR, f"{prefix}.json")
        if not os.path.exists(path):
            print(f"[skip] {path} not found - train it first: python src/sgad/train_sgad.py --encoder "
                  f"{args.encoder} --protocol {protocol}")
            continue
        with open(path) as fh:
            trained = {f["fold"]: f for f in json.load(fh)["folds"]}
        folds = args.folds if args.folds is not None else sorted(trained)
        results = []
        for f in folds:
            if f not in trained or f >= n_folds(protocol, cfg):
                print(f"[skip] {protocol} fold {f}: not trained")
                continue
            W = trained[f].get("SGAD_W", trained[f].get("hyperparameters", {}).get("SGAD_W"))
            print(f"evaluating {args.encoder} {protocol} fold {f} (W={W}) ...", flush=True)
            results.append((f, evaluate_fold(args.encoder, prefix, protocol, f, W, win, streams, speech, device)))
        if not results:
            continue
        names = [("test", "LOSO" if protocol == "si" else protocol.upper())]
        if protocol == "si":
            names.append(("test_losao", "LOSAO"))
        for key, title in names:
            m, s = report(f"{args.encoder} {title}", [(f, r[key]) for f, r in results])
            table.append((title, len(results), m, s))

    if table:
        print("\n| Encoder | Protocol | Folds | SGAD accuracy |\n|---|---|---|---|")
        for title, n, m, s in table:
            print(f"| {args.encoder} | {title} | {n} | {m:.2f} ± {s:.2f}% |")


if __name__ == "__main__":
    main()
