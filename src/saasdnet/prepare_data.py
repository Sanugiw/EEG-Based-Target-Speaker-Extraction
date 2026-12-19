"""
One-off preprocessing -> cache/ :
  1. per subject: parse events, band-pass EEG into 5 sub-bands (float16 .npy, memory-mapped later)
  2. speech features for every stimulus (left / right ear) -> cache/audio_feats.npz
  3. cache/meta.pkl with per-trial stimulus code, audio offset and switch segments

Usage:
    python prepare_data.py --eeg_root ../eeg --audio_root ../dataset/audio
    python prepare_data.py --speech_feature mel          # no wav2vec / transformers needed
"""

import argparse
import os
import pickle

import numpy as np

import saasd_config as cfg
from saasd_data import (bandpass_bank, group_events_by_trial, load_stim_list,
                        load_subject_mat, resolve_audio_path, trial_info)
import speech_features as sf


def prepare_eeg(args, stim):
    meta = {}
    os.makedirs(args.cache_dir, exist_ok=True)
    stim_codes = set(stim.keys())
    for s in args.subjects:
        mat = os.path.join(args.eeg_root, s, f"{s}.mat")
        if not os.path.exists(mat):
            print(f"[warn] {mat} not found, skipping {s}")
            continue
        data, events = load_subject_mat(mat)
        C, Tt, n_trials = data.shape
        grouped = group_events_by_trial(events)

        trials = []
        for t in range(1, n_trials + 1):
            code, offset, segments = trial_info(grouped, t, Tt, stim_codes)
            if code is None:
                print(f"[warn] {s} trial {t}: no stimulus-start code found, trial dropped")
                continue
            if not segments:
                print(f"[warn] {s} trial {t}: no 179/184 events, trial dropped")
                continue
            trials.append({"trial": t, "code": code, "offset": offset, "segments": segments})
        meta[s] = {"n_channels": C, "n_samples": Tt, "n_trials": n_trials, "trials": trials}

        out_path = os.path.join(args.cache_dir, f"{s}_bands.npy")
        if os.path.exists(out_path) and not args.force_eeg:
            print(f"{s}: cache exists, kept ({len(trials)} usable trials)")
            continue
        arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                        shape=(n_trials, len(cfg.BANDS), C, Tt))
        for t in range(n_trials):
            arr[t] = bandpass_bank(data[:, :, t]).astype(np.float16)
        arr.flush()
        del arr
        print(f"{s}: {n_trials} trials filtered -> {out_path}  ({len(trials)} usable)")
    return meta


def prepare_speech(args, stim, codes, n_samples):
    paths = {}
    for c in sorted(codes, key=int):
        p = resolve_audio_path(args.audio_root, stim[c]["mix_file"])
        if p is None:
            print(f"[warn] audio for trigger {c} ({stim[c]['mix_file']}) not found, trials with it will be dropped")
        else:
            paths[c] = p
    print(f"Found audio for {len(paths)}/{len(codes)} stimuli")

    feats = {}
    if args.speech_feature == "mel":
        for c, p in paths.items():
            l, r = sf.load_wav_stereo(p)
            _check_channels(c, l, r)
            feats[c] = np.stack([sf.mel_features(l, n_samples), sf.mel_features(r, n_samples)])
        allf = np.concatenate([f.transpose(0, 2, 1).reshape(-1, f.shape[1]) for f in feats.values()])
        mu, sd = allf.mean(0), allf.std(0) + 1e-6
        for c in feats:
            feats[c] = ((feats[c] - mu[None, :, None]) / sd[None, :, None]).astype(np.float32)
        # Keep the training normalization so downstream extractors can present their generated candidate streams
        # to the frozen SGAD speech projection in exactly the same feature space.
        np.savez(os.path.join(args.cache_dir, "audio_feats_stats.npz"), mean=mu.astype(np.float32),
                 std=sd.astype(np.float32))
    else:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"wav2vec 2.0 ({cfg.W2V_MODEL}, layer {cfg.W2V_LAYER}) on {device}")
        raw_dir = os.path.join(args.cache_dir, "w2v_raw")
        os.makedirs(raw_dir, exist_ok=True)
        ext = None
        times = None
        for c, p in paths.items():
            files = [os.path.join(raw_dir, f"{c}_{ch}.npy") for ch in (0, 1)]
            if all(os.path.exists(f) for f in files):
                continue
            if ext is None:
                ext = sf.W2VExtractor(cfg.W2V_MODEL, cfg.W2V_LAYER, device)
            l, r = sf.load_wav_stereo(p)
            _check_channels(c, l, r)
            for ch, wav in enumerate((l, r)):
                h, _ = ext(wav)
                np.save(files[ch], h.astype(np.float16))
            print(f"  wav2vec done for trigger {c}")
        n_frames = np.load(os.path.join(raw_dir, f"{next(iter(paths))}_0.npy"), mmap_mode="r").shape[0]
        times = (np.arange(n_frames) * 320 + 200) / sf.SR

        # PCA over (sub-sampled) frames of all stimuli: unsupervised, audio only
        from sklearn.decomposition import PCA
        sub = []
        for c in paths:
            for ch in (0, 1):
                sub.append(np.load(os.path.join(raw_dir, f"{c}_{ch}.npy"))[::4].astype(np.float32))
        pca = PCA(n_components=cfg.SPEECH_PCA_DIM, random_state=0).fit(np.concatenate(sub))
        print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")
        proj = pca.transform(np.concatenate(sub))
        mu, sd = proj.mean(0), proj.std(0) + 1e-6

        for c in paths:
            chans = []
            for ch in (0, 1):
                h = np.load(os.path.join(raw_dir, f"{c}_{ch}.npy")).astype(np.float32)
                z = (pca.transform(h) - mu) / sd
                chans.append(sf.resample_to_eeg(z, times, n_samples))
            feats[c] = np.stack(chans).astype(np.float32)           # (2, 64, T)

    np.savez(os.path.join(args.cache_dir, "audio_feats.npz"), **feats)
    dim = next(iter(feats.values())).shape[1]
    print(f"Saved speech features for {len(feats)} stimuli, dim={dim}")
    return dim


def _check_channels(code, l, r):
    n = min(len(l), 16000 * 20)
    if np.corrcoef(l[:n], r[:n])[0, 1] > 0.95:
        print(f"[warn] trigger {code}: left/right channels are nearly identical - "
              f"left/right streams are not separable in this wav")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eeg_root", default=cfg.EEG_ROOT)
    ap.add_argument("--audio_root", default=cfg.AUDIO_ROOT)
    ap.add_argument("--stim_list", default=None, help="default: <eeg_root>/StimList.xlsx")
    ap.add_argument("--cache_dir", default=cfg.CACHE_DIR)
    ap.add_argument("--subjects", nargs="+", default=cfg.SUBJECTS)
    ap.add_argument("--speech_feature", choices=["w2v", "mel"], default=cfg.SPEECH_FEATURE)
    ap.add_argument("--device", default=None)
    ap.add_argument("--force_eeg", action="store_true", help="re-filter EEG even if cache exists")
    ap.add_argument("--skip_speech", action="store_true")
    args = ap.parse_args()

    stim = load_stim_list(args.stim_list or os.path.join(args.eeg_root, "StimList.xlsx"))
    print(f"StimList: {len(stim)} stimuli")

    meta = prepare_eeg(args, stim)
    if not meta:
        raise RuntimeError("No subject data found")
    n_samples = next(iter(meta.values()))["n_samples"]
    codes = {t["code"] for m in meta.values() for t in m["trials"]}

    speech_dim = None
    if not args.skip_speech:
        speech_dim = prepare_speech(args, stim, codes, n_samples)

    info = {"subjects": meta, "bands": cfg.BANDS, "fs": cfg.FS,
            "speech_feature": args.speech_feature, "speech_dim": speech_dim}
    with open(os.path.join(args.cache_dir, "meta.pkl"), "wb") as f:
        pickle.dump(info, f)
    print("Done. meta.pkl written.")


if __name__ == "__main__":
    main()
