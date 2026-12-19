"""Run trained SGAD FCTNet folds against NeuroDAC-Flow's generated voices.

Unlike src/sgad/export_decisions.py, the test speech features here come from loop_streams.npz, not the clean AASD
channels.  Validation evidence remains clean and is used only to fit the causal HSMM emission temperature; every
test listen is decoded by the LOAO fold that never trained on its stimulus.

    cd src/gen_switch_tse
    ../../.venv/bin/python export_fctnet_generated.py --run_name fctnet_loao_mel_ndf
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch

import config as C

SGAD_DIR = C.ROOT / "src" / "sgad"
SAASD_DIR = C.ROOT / "src" / "saasdnet"
sys.path[:0] = [str(SGAD_DIR), str(SAASD_DIR)]
import sgad_config as SC
from sgad_data import EEGStore, WindowIndex, assign_splits, build_streams, load_cache, n_folds
from sgad_encoders import MatchModel
from sgad_hsmm import Decoder
from speech_features import mel_features
from train_sgad import per_stream, run_windows


def generated_features(streams_path, listens, stats_path):
    z = np.load(streams_path)
    st = np.load(stats_path)
    mu, sd = st["mean"][:, None], st["std"][:, None]
    by_mix = {}
    for l in listens:
        by_mix.setdefault(l["mix_file"], l)
    out = {}
    for mix_file, l in by_mix.items():
        key = f"clean__{mix_file}"
        if key not in z.files:
            continue
        slots = z[key].astype(np.float32)
        # NeuroDAC slot 0 is male and slot 1 female.  SGAD's labels are physical left/right, so restore that order.
        lr = slots if l["left_gender"] == "male" else slots[::-1]
        f = np.stack([mel_features(w, C.TRIAL_SAMPLES) for w in lr])
        out[str(l["trigger"])] = ((f - mu[None]) / sd[None]).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="fctnet_loao_mel_ndf")
    ap.add_argument("--streams", default=str(C.OUT_DIR / "loop_streams.npz"))
    ap.add_argument("--stats", default=str(C.ROOT / "cache" / "audio_feats_stats.npz"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    win, step = int(round(SC.WINDOW_SEC * SC.FS)), max(1, int(round(SC.STEP_SEC * SC.FS)))
    meta, clean_speech = load_cache(SC.CACHE_DIR, SC.SPEECH_FILE)
    streams_all = build_streams(meta, clean_speech, SC.SUBJECTS, win, step)

    # Reuse the shared trial mapping rather than duplicating event parsing.
    import json
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    generated = generated_features(args.streams, listens, args.stats)
    wanted = set(generated)
    print(f"generated speech features: {len(generated)} stimuli ({sorted(wanted, key=int)})", flush=True)

    out, correct, total = {}, 0, 0
    for fold in range(n_folds("loao", SC)):
        streams = [copy.copy(s) for s in streams_all]
        assign_splits(streams, "loao", fold, SC)
        train = [s for s in streams if s["split"] == "train"]
        val = [s for s in streams if s["split"] == "val"]
        test = [s for s in streams if s["split"] == "test" and s["code"] in wanted]
        if not test:
            continue
        speech = dict(clean_speech)
        speech.update(generated)
        store = EEGStore(SC.CACHE_DIR, val + test, speech, win, device)
        model = MatchModel("fctnet", store.n_bands, store.n_ch, store.speech_dim, SC.D_MODEL).to(device)
        ckpt = Path(SC.CHECKPOINT_DIR) / f"{args.run_name}_fold{fold}_encoders.pt"
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

        items = {}
        for name, part in (("val", val), ("test", test)):
            idx = WindowIndex(store, part)
            items[name] = per_stream(part, idx, *run_windows(model, store, idx), SC.STATE_R_SEC)
            for it, s in zip(items[name], part):
                it.update(trial=s["trial"], code=s["code"], starts=s["starts"])
        dec = Decoder(train, items["val"], step / SC.FS, "hsmm", 0.0)
        probs = dec.probs(items["test"])
        for it, p in zip(items["test"], probs):
            key = f"{it['subj']}_trial{it['trial']:02d}"
            pred = (p > 0.5).astype(np.int8)
            out.update({f"{key}__starts": it["starts"], f"{key}__p_right": p.astype(np.float32),
                        f"{key}__pred": pred, f"{key}__y": it["y"].astype(np.int8)})
            correct += int((pred == it["y"]).sum())
            total += len(pred)
        print(f"fold {fold}: {len(test)} generated-voice listens, running accuracy {100 * correct / total:.2f}%",
              flush=True)
        del model, store
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    path = Path(args.out) if args.out else C.ROOT / "cache" / "sgad" / f"decisions_{args.run_name}_generated_hsmm.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print(f"{len(out) // 4} streams, generated-voice window accuracy {100 * correct / total:.2f}% -> {path}")


if __name__ == "__main__":
    main()
