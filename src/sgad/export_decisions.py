"""
Export SGAD's per-window left/right decisions for every trial, for use by ../flowtse/evaluate.py --decisions.

Protocol LOAO: each stimulus is held out in exactly one of the 3 folds, so every (subject, trial) stream is decoded
by the fold model that never saw its stimulus (subject seen, audio unseen). The decisions of the 3 folds are merged:

    cache/sgad/decisions_<run>.npz   key "<subject>_trial<NN>" -> starts (EEG sample of each 1 s window, 128 Hz,
                                      same coordinates as the attention segments), pred (0 = left, 1 = right),
                                      y (true dominant side of the window, for checking)

    python src/sgad/export_decisions.py                      # fctnet, Mel, 1 s windows (the best run)
    python src/sgad/export_decisions.py --protocol loto      # decisions on the LOTO held-out thirds only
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
from train_sgad import per_stream, run_windows, sgad_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["fctnet", "cnnt", "cnnt_lite"], default="fctnet")
    ap.add_argument("--protocol", choices=["loto", "loao"], default="loao")
    ap.add_argument("--speech", choices=["mel", "w2v"], default="mel")
    ap.add_argument("--window_sec", type=float, default=cfg.WINDOW_SEC)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    speech_file = cfg.SPEECH_FILE if args.speech == "mel" else cfg.SPEECH_FILE_W2V
    win = int(round(args.window_sec * cfg.FS))
    meta, speech = load_cache(cfg.CACHE_DIR, speech_file)
    streams_all = build_streams(meta, speech, cfg.SUBJECTS, win, max(1, int(round(cfg.STEP_SEC * cfg.FS))))

    prefix = f"{args.encoder}_{args.protocol}_{cfg.run_tag(speech_file, args.window_sec)}"
    with open(os.path.join(cfg.RESULTS_DIR, f"{prefix}.json")) as fh:
        trained = {f["fold"]: f for f in json.load(fh)["folds"]}

    out, correct, total = {}, 0, 0
    for fold in sorted(trained):
        if fold >= n_folds(args.protocol, cfg):
            continue
        W = trained[fold].get("SGAD_W", trained[fold].get("hyperparameters", {}).get("SGAD_W"))
        streams = [dict(s) for s in streams_all]
        assign_splits(streams, args.protocol, fold, cfg)
        test = [s for s in streams if s["split"] == "test"]
        store = EEGStore(cfg.CACHE_DIR, test, speech, win, device)
        name = f"{prefix}_fold{fold}"
        model = MatchModel(args.encoder, store.n_bands, store.n_ch, store.speech_dim, cfg.D_MODEL).to(device)
        model.load_state_dict(torch.load(os.path.join(cfg.CHECKPOINT_DIR, f"{name}_encoders.pt"),
                                         map_location=device, weights_only=True))
        sgad = SGAD(cfg.D_MODEL, cfg.D_K, W, cfg.G_MIN, cfg.G_MAX).to(device)
        sgad.load_state_dict(torch.load(os.path.join(cfg.CHECKPOINT_DIR, f"{name}_sgad.pt"),
                                        map_location=device, weights_only=True))
        idx = WindowIndex(store, test)
        items = per_stream(test, idx, *run_windows(model, store, idx), cfg.STATE_R_SEC)
        preds = sgad_predict(sgad, items, device)
        for s, it, p in zip(test, items, preds):
            out[f"{s['subject']}_trial{s['trial']:02d}"] = dict(starts=s["starts"], pred=p.astype(np.int8),
                                                               y=s["labels"].astype(np.int8))
            correct += int((p == it["y"]).sum())
            total += len(p)
        print(f"fold {fold} (W={W}): {len(test)} streams, running window accuracy {100 * correct / total:.2f} %",
              flush=True)
        del store
        torch.cuda.empty_cache()

    path = args.out or os.path.join(cfg.CACHE_DIR, "sgad", f"decisions_{prefix}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **{f"{k}__{f}": v for k, d in out.items() for f, v in d.items()})
    print(f"{len(out)} streams, window accuracy {100 * correct / total:.2f} % -> {path}")


if __name__ == "__main__":
    main()
