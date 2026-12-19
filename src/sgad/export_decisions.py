"""
Export per-window attention decisions for every trial, for a downstream extraction model.

Protocol LOAO: each stimulus is held out in exactly one of the 3 folds, so every (subject, trial) stream is decoded
by the fold model that never saw its stimulus (subject seen, audio unseen). The decisions of the 3 folds are merged:

    cache/sgad/decisions_<run>_<decision>[_lag<L>s].npz   key "<subject>_trial<NN>__<field>":
        starts   EEG sample of each 1 s window (128 Hz, same coordinates as the attention segments; 0.2 s apart)
        p_right  P(attention on the right ear) from the HSMM / HMM (absent for --decision sgad)
        pred     hard decision, 0 = left, 1 = right (p_right > 0.5)
        y        true dominant side of the window, for checking

    python src/sgad/export_decisions.py                      # HSMM (causal), fctnet, Mel, 1 s windows
    python src/sgad/export_decisions.py --lag_sec 2          # HSMM deciding 2 s late (more accurate)
    python src/sgad/export_decisions.py --decision sgad      # the paper's SGAD layer (hard decisions only)
    python src/sgad/export_decisions.py --protocol loto      # decisions on the LOTO held-out thirds only
"""

import argparse
import json
import os

import numpy as np
import torch

import sgad_config as cfg
from evaluate_sgad import fold_evidence
from sgad_data import build_streams, load_cache, n_folds
from sgad_hsmm import Decoder
from sgad_model import SGAD
from train_sgad import sgad_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["fctnet", "cnnt", "cnnt_lite"], default="fctnet")
    ap.add_argument("--protocol", choices=["loto", "loao"], default="loao")
    ap.add_argument("--speech", choices=["mel", "w2v"], default="mel")
    ap.add_argument("--window_sec", type=float, default=cfg.WINDOW_SEC)
    ap.add_argument("--decision", choices=["hsmm", "hmm", "sgad"], default="hsmm")
    ap.add_argument("--lag_sec", type=float, default=0.0, help="HSMM / HMM latency: 0 = causal")
    ap.add_argument("--run_name", default=None,
                    help="checkpoint/result prefix; default is derived from encoder, protocol and speech")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    speech_file = cfg.SPEECH_FILE if args.speech == "mel" else cfg.SPEECH_FILE_W2V
    win, step = int(round(args.window_sec * cfg.FS)), max(1, int(round(cfg.STEP_SEC * cfg.FS)))
    meta, speech = load_cache(cfg.CACHE_DIR, speech_file)
    streams_all = build_streams(meta, speech, cfg.SUBJECTS, win, step)

    prefix = args.run_name or f"{args.encoder}_{args.protocol}_{cfg.run_tag(speech_file, args.window_sec)}"
    with open(os.path.join(cfg.RESULTS_DIR, f"{prefix}.json")) as fh:
        trained = {f["fold"]: f for f in json.load(fh)["folds"]}

    out, correct, total = {}, 0, 0
    for fold in sorted(trained):
        if fold >= n_folds(args.protocol, cfg):
            continue
        train, items = fold_evidence(args.encoder, prefix, args.protocol, fold, win, streams_all, speech, device)
        test = items["test"]
        if args.decision == "sgad":
            W = trained[fold].get("SGAD_W", trained[fold].get("hyperparameters", {}).get("SGAD_W"))
            sgad = SGAD(cfg.D_MODEL, cfg.D_K, W, cfg.G_MIN, cfg.G_MAX).to(device)
            sgad.load_state_dict(torch.load(os.path.join(cfg.CHECKPOINT_DIR, f"{prefix}_fold{fold}_sgad.pt"),
                                            map_location=device, weights_only=True))
            probs, preds, info = None, sgad_predict(sgad, test, device), f"W={W}"
        else:
            dec = Decoder(train, items["val"], step / cfg.FS, args.decision, args.lag_sec)
            probs = dec.probs(test)
            preds, info = [(p > 0.5).astype(int) for p in probs], f"tau={dec.tau}"
        for k, it in enumerate(test):
            key = f"{it['subj']}_trial{it['trial']:02d}"
            d = dict(starts=it["starts"], pred=preds[k].astype(np.int8), y=it["y"].astype(np.int8))
            if probs is not None:
                d["p_right"] = probs[k].astype(np.float32)
            out[key] = d
            correct += int((preds[k] == it["y"]).sum())
            total += len(preds[k])
        print(f"fold {fold} ({info}): {len(test)} streams, running window accuracy {100 * correct / total:.2f} %",
              flush=True)

    lag = f"_lag{args.lag_sec:g}s" if args.decision != "sgad" and args.lag_sec else ""
    path = args.out or os.path.join(cfg.CACHE_DIR, "sgad", f"decisions_{prefix}_{args.decision}{lag}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **{f"{k}__{f}": v for k, d in out.items() for f, v in d.items()})
    print(f"{len(out)} streams, window accuracy {100 * correct / total:.2f} % -> {path}")


if __name__ == "__main__":
    main()
