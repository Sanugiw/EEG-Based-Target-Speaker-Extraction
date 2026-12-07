"""Data for Encoder_NODE.

    python data.py                  # build cache/Encoder_NODE (EEG + listens), ~1 GB, a few minutes
    python data.py --speech env     # also build envelope features (otherwise the shared 28-band Mel is used)

CACHE (cache/Encoder_NODE)
    eeg_S<n>.npy   (60, 62, 7680) float16   band-passed, per-trial z-scored, then Euclidean-aligned per
                                            subject (reference covariance from TRAIN-split trials only)
    listens.json   one entry per labelled EEG trial: subject, trial (0-based), trigger, trial_id, split,
                   left_gender, mix_file, segments [[start, end, side]] in EEG samples (side 0 = left)
    env_feats.npz  optional, trigger -> (2, 16, 7680): 8 log-spaced band envelopes + their onsets per ear

Labels are per EEG sample: the ear attended from one 179/184 marker to the next; samples before the first
marker are unknown (-1). Ear = stream index, because wav channel 0 is the left talker and 1 the right.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
import torch
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from torch.utils.data import Dataset

import config as C


# ================================================================ StimList / audio / events
def load_stimlist():
    """trigger -> dict(trial_id, mix_file, left_gender). Column names carry stray tabs."""
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    out = {}
    for _, r in df.iterrows():
        if pd.isna(r["Trigger"]):
            continue
        left_male = str(r["EarCondition"]).strip().lower().startswith("left male")
        out[int(r["Trigger"])] = dict(trial_id=int(r["TrialID"]), mix_file=str(r["MixFile"]).strip(),
                                      left_gender="male" if left_male else "female")
    return out


def split_of(trial_id):
    if trial_id in C.TEST_TRIALS:
        return "test"
    return "val" if trial_id in C.VAL_TRIALS else "train"


def audio_path(mix_file):
    """StimList says mix_001.wav; the folder holds mixed_001.wav."""
    n = int(re.search(r"(\d+)", mix_file).group(1))
    return C.AUDIO_DIR / f"mixed_{n:03d}.wav"


def load_stereo(path, sr=C.SR):
    """(2, N) float32 at sr: row 0 = left talker, row 1 = right talker."""
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if x.shape[1] != 2:
        raise ValueError(f"{path.name}: expected dichotic stereo, got {x.shape[1]} channel(s)")
    if fs != sr:
        from math import gcd
        g = gcd(int(fs), sr)
        x = resample_poly(x, sr // g, int(fs) // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(x.T)


def load_mat(subj):
    """-> data (trials, 62, 7680) float32, events: per trial [(code, sample from trial start)] by time.
    The (channel, sample, trial) layout is asserted: a swapped array still looks like EEG."""
    eeg = sio.loadmat(str(C.EEG_DIR / subj / f"{subj}.mat"), squeeze_me=True,
                      struct_as_record=False)["EEG_new"]
    data = np.asarray(eeg.data, np.float32)
    n_ch, pnts, n_trials = data.shape
    if n_ch != C.N_CH or pnts != C.TRIAL_SAMPLES:
        raise ValueError(f"{subj}: EEG_new.data is {data.shape}, expected ({C.N_CH}, {C.TRIAL_SAMPLES}, n)")
    events = [[] for _ in range(n_trials)]
    for typ, lat, _, _, epoch in eeg.event:
        k = int(epoch) - 1
        events[k].append((int(typ), int(round(float(lat) - 1 - k * pnts))))
    return np.ascontiguousarray(data.transpose(2, 0, 1)), [sorted(e, key=lambda x: x[1]) for e in events]


def attention_segments(events, stim):
    """(stimulus trigger | None, [[start, end, side]]) in EEG samples from the trial start."""
    trigger = next((c for c, _ in events if c in stim), None)
    n = C.TRIAL_SAMPLES
    switches = sorted(((max(0, min(t, n)), C.LABEL_CODES[c]) for c, t in events if c in C.LABEL_CODES),
                      key=lambda x: x[0])
    segments = []
    for i, (start, side) in enumerate(switches):
        end = switches[i + 1][0] if i + 1 < len(switches) else n
        if end > start:
            segments.append([int(start), int(end), int(side)])
    return trigger, segments


def label_timeline(segments, n=C.TRIAL_SAMPLES):
    lab = np.full(n, -1, np.int8)
    for start, end, side in segments:
        lab[start:end] = side
    return lab


# ================================================================ EEG preprocessing
def preprocess(trial):
    """(62, T) -> band-pass + per-channel z-score."""
    sos = butter(4, C.BANDPASS, btype="band", fs=C.EEG_FS, output="sos")
    x = sosfiltfilt(sos, trial.astype(np.float64), axis=1)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)


def ea_matrix(trials):
    """Euclidean alignment: R^{-1/2} of the mean trial covariance (He & Wu, 2019)."""
    R = np.mean([t @ t.T / t.shape[1] for t in trials], axis=0)
    w, V = np.linalg.eigh(R)
    return (V * (1.0 / np.sqrt(np.maximum(w, 1e-8)))) @ V.T


# ================================================================ speech envelopes (optional)
def envelope_features(wav):
    """(16, 7680): 8 log-spaced band envelopes (|hilbert|^0.6) + half-wave rectified onsets, at 128 Hz."""
    edges = np.geomspace(C.ENV_FMIN, C.ENV_FMAX, C.ENV_BANDS + 1)
    env = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sos = butter(4, (lo, hi), btype="band", fs=C.SR, output="sos")
        e = np.abs(hilbert(sosfiltfilt(sos, wav))) ** C.ENV_POWER
        env.append(resample_poly(e, 1, C.SR // C.EEG_FS))
    env = np.stack(env)[:, :C.TRIAL_SAMPLES]
    if env.shape[1] < C.TRIAL_SAMPLES:
        env = np.pad(env, ((0, 0), (0, C.TRIAL_SAMPLES - env.shape[1])), mode="edge")
    onset = np.maximum(np.diff(env, axis=1, prepend=env[:, :1]), 0)
    return np.concatenate([env, onset]).astype(np.float32)


# ================================================================ cache build
def build_cache(args):
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stim = load_stimlist()
    listens = []
    if args.skip_eeg:                                       # envelopes only, from the existing listens.json
        with open(C.CACHE_DIR / "listens.json") as f:
            listens = json.load(f)
    for subj in ([] if args.skip_eeg else args.subjects):
        data, events = load_mat(subj)
        subj_listens = []
        for k, ev in enumerate(events):
            trigger, segments = attention_segments(ev, stim)
            if trigger is None or not segments:
                print(f"  [warn] {subj} trial {k + 1}: {'no stimulus trigger' if trigger is None else 'no 179/184'}, dropped")
                continue
            st = stim[trigger]
            subj_listens.append(dict(subject=subj, trial=k, trigger=trigger, trial_id=st["trial_id"],
                                     split=split_of(st["trial_id"]), left_gender=st["left_gender"],
                                     mix_file=st["mix_file"], segments=segments))
        x = np.stack([preprocess(t) for t in data])
        train = [l["trial"] for l in subj_listens if l["split"] == "train"]
        x = np.einsum("ij,kjt->kit", ea_matrix(x[train]), x)
        np.save(C.CACHE_DIR / f"eeg_{subj}.npy", np.clip(x, -C.CLIP, C.CLIP).astype(np.float16))
        n_split = {s: sum(l["split"] == s for l in subj_listens) for s in ("train", "val", "test")}
        print(f"{subj}: {len(subj_listens)} listens {n_split}")
        listens += subj_listens
    if not args.skip_eeg:
        with open(C.CACHE_DIR / "listens.json", "w") as f:
            json.dump(listens, f)

    if args.speech == "env":
        feats = {}
        for trig in sorted({l["trigger"] for l in listens}):
            x = load_stereo(audio_path(stim[trig]["mix_file"]))
            feats[str(trig)] = np.stack([envelope_features(x[0]), envelope_features(x[1])])
            print(f"  envelopes: trigger {trig}")
        allf = np.concatenate([f.transpose(0, 2, 1).reshape(-1, f.shape[1]) for f in feats.values()])
        mu, sd = allf.mean(0), allf.std(0) + 1e-6
        np.savez(C.CACHE_DIR / "env_feats.npz",
                 **{k: ((v - mu[None, :, None]) / sd[None, :, None]).astype(np.float32) for k, v in feats.items()})
    print(f"Done: {len(listens)} listens -> {C.CACHE_DIR}")


# ================================================================ runtime store
class Store:
    """Memory-mapped EEG, listens with label timelines, and per-stimulus speech features."""

    def __init__(self, speech=C.SPEECH):
        with open(C.CACHE_DIR / "listens.json") as f:
            self.listens = json.load(f)
        self.subjects = sorted({l["subject"] for l in self.listens}, key=lambda s: int(s[1:]))
        self.subj_idx = {s: i for i, s in enumerate(self.subjects)}
        self.eeg = {s: np.load(C.CACHE_DIR / f"eeg_{s}.npy", mmap_mode="r") for s in self.subjects}
        path = {"mel": C.SHARED_MEL, "env": C.CACHE_DIR / "env_feats.npz"}.get(
            speech, C.CACHE_DIR / f"speech_{speech}.npz")       # e.g. w2v14 -> speech_w2v14.npz (speech_w2v.py)
        if not path.exists():
            hint = {"mel": "run src/saasdnet/prepare_data.py --speech_feature mel",
                    "env": "run python data.py --speech env"}.get(speech, "run python speech_w2v.py")
            raise FileNotFoundError(f"{path} missing: {hint}")
        npz = np.load(path)
        self.feats = {int(k): npz[k].astype(np.float32) for k in npz.files}   # (2, F, 7680)
        self.n_feat = next(iter(self.feats.values())).shape[1]
        for l in self.listens:
            l["labels"] = label_timeline(l["segments"])
            known = np.flatnonzero(l["labels"] >= 0)
            l["first"] = int(known[0]) if len(known) else C.TRIAL_SAMPLES

    def split(self, name):
        return [l for l in self.listens if l["split"] == name]

    def partner(self, l):
        """Shuffle control: another listen of the same subject with a different stimulus."""
        cands = [m for m in self.listens if m["subject"] == l["subject"] and m["trigger"] != l["trigger"]]
        return cands[(l["trial"] * 7) % len(cands)]

    def full_batch(self, listens, eeg_from=None, mirror=False):
        """Whole trials. EEG (B, 62, 7680); speech from INIT_S - 0.5 s; labels at 64 Hz over the output."""
        init_n, lag_n = int(C.INIT_S * C.EEG_FS), 2 * C.MAX_LAG
        src = eeg_from or listens
        eeg = np.stack([self.eeg[m["subject"]][m["trial"]].astype(np.float32) for m in src])
        if mirror:
            eeg = eeg[:, C.MIRROR_PERM]
        sp = np.stack([self.feats[l["trigger"]][:, :, init_n - lag_n:] for l in listens])
        lab = np.stack([l["labels"][init_n::2] for l in listens]).astype(np.int64)
        subj = np.array([self.subj_idx[m["subject"]] for m in src])
        return dict(eeg=eeg, sp=sp, lab=lab, subj=subj)


class CropDataset(Dataset):
    """Random training crops: INIT_S of EEG to build the initial state, then OUT_S of output.

    Returns eeg (62, init + out) at 128 Hz; sp / sp_neg (2, F, lag + out) speech of both streams starting
    0.5 s before the output (EEG lags speech), sp_neg from another time of the same stimulus; lab (out / 2,)
    attended stream index at 64 Hz (-1 unknown); subj index.
    """

    def __init__(self, store, listens, out_s, length, train=True):
        self.store, self.length, self.train = store, length, train
        self.init_n, self.out_n, self.lag_n = int(C.INIT_S * C.EEG_FS), int(out_s * C.EEG_FS), 2 * C.MAX_LAG
        self.items = [l for l in listens if max(l["first"], self.init_n) <= C.TRIAL_SAMPLES - self.out_n]
        if not self.items:
            raise ValueError("no listen is long enough for this crop length")
        self.rng = np.random.default_rng(C.SEED)

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng, l = self.rng, self.items[self.rng.integers(len(self.items))]
        lo, hi = max(l["first"], self.init_n), C.TRIAL_SAMPLES - self.out_n
        o = 2 * int(rng.integers((lo + 1) // 2, hi // 2 + 1))            # even: keeps the 64 Hz grid aligned
        eeg = self.store.eeg[l["subject"]][l["trial"], :, o - self.init_n:o + self.out_n].astype(np.float32)
        f = self.store.feats[l["trigger"]]
        sp = f[:, :, o - self.lag_n:o + self.out_n]
        cands = np.arange(self.lag_n, C.TRIAL_SAMPLES - self.out_n + 1, 2)
        cands = cands[np.abs(cands - o) >= int(C.NEG_MIN_GAP_S * C.EEG_FS)]
        c = int(rng.choice(cands))
        sp_neg = f[:, :, c - self.lag_n:c + self.out_n]
        lab = l["labels"][o:o + self.out_n:2].astype(np.int64)

        if self.train:
            if rng.random() < C.MIRROR_P:
                eeg = eeg[C.MIRROR_PERM]
            eeg[rng.random(C.N_CH) < C.ELEC_DROP] = 0.0
            eeg = eeg + C.NOISE_STD * rng.standard_normal(eeg.shape).astype(np.float32)
            if rng.random() < C.PAIR_SWAP_P:
                sp, sp_neg = sp[::-1], sp_neg[::-1]
                lab = np.where(lab >= 0, 1 - lab, lab)
        return dict(eeg=torch.from_numpy(np.ascontiguousarray(eeg)),
                    sp=torch.from_numpy(np.ascontiguousarray(sp)),
                    sp_neg=torch.from_numpy(np.ascontiguousarray(sp_neg)),
                    lab=torch.from_numpy(lab), subj=torch.tensor(self.store.subj_idx[l["subject"]]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=C.SUBJECTS)
    ap.add_argument("--speech", choices=["mel", "env"], default="mel",
                    help="env also builds envelope features; mel uses the shared cache/audio_feats.npz")
    ap.add_argument("--skip_eeg", action="store_true", help="keep the EEG cache; only build speech features")
    build_cache(ap.parse_args())
