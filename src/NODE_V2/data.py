"""Data for NODE_V2.

    python data.py        # build cache/NODE_V2/audio64.npz (~90 MB, ~1 min)

The EEG is NOT re-cached: NODE_V2 reads Encoder_NODE's cache (cache/Encoder_NODE/eeg_S<n>.npy, band-passed
0.5-32 Hz, z-scored, Euclidean-aligned with train trials only; listens.json with the 179/184 segments and the
same StimList split), so the two encoders see identical inputs and labels.

CACHE (cache/NODE_V2)
    audio64.npz   trigger -> (3, N_MEL, 3840) float16: log-Mel of [mono mixture L+R, left talker, right talker],
                  n_fft 512, hop 250 at 16 kHz = 64 Hz, causal framing (frame j ends at sample (j + 1) * 250,
                  i.e. at the time of e(t) frame j). Standardised per band with train-stimulus mixture stats.
"""
import json
import re

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import config as C

N_FRAMES = C.TRIAL_SAMPLES // 2                     # 3840 frames of 64 Hz per 60 s trial


# ================================================================ audio
def audio_path(mix_file):
    n = int(re.search(r"(\d+)", mix_file).group(1))
    return C.AUDIO_DIR / f"mixed_{n:03d}.wav"


def load_stereo(path, sr=C.SR):
    """(2, N) float32: row 0 = left talker, row 1 = right talker."""
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if x.shape[1] != 2:
        raise ValueError(f"{path.name}: expected dichotic stereo")
    if fs != sr:
        from math import gcd
        g = gcd(int(fs), sr)
        x = resample_poly(x, sr // g, int(fs) // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(x.T)


def causal_logmel(wav):
    """(N,) 16 kHz -> (N_MEL, 3840) log-Mel, frame j covering samples [(j+1)*HOP - N_FFT, (j+1)*HOP)."""
    mel = torchaudio.transforms.MelSpectrogram(C.SR, n_fft=C.N_FFT, hop_length=C.HOP, n_mels=C.N_MEL,
                                               center=False, power=2.0)
    x = torch.from_numpy(wav)
    x = torch.nn.functional.pad(x, (C.N_FFT - C.HOP, 0))
    m = torch.log(mel(x) + 1e-8)[:, :N_FRAMES]
    if m.shape[1] < N_FRAMES:
        m = torch.nn.functional.pad(m, (0, N_FRAMES - m.shape[1]), value=float(m.min()))
    return m.numpy()


def build_audio_cache():
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    mix_of = {l["trigger"]: l["mix_file"] for l in listens}
    train_trig = {l["trigger"] for l in listens if l["split"] == "train"}
    feats = {}
    for trig, mix in sorted(mix_of.items()):
        x = load_stereo(audio_path(mix))
        feats[trig] = np.stack([causal_logmel(x[0] + x[1]), causal_logmel(x[0]), causal_logmel(x[1])])
        print(f"  trigger {trig}: {mix}")
    ref = np.concatenate([feats[t][0] for t in train_trig], 1)
    mu, sd = ref.mean(1), ref.std(1) + 1e-6
    np.savez(C.CACHE_DIR / "audio64.npz",
             **{str(t): ((v - mu[None, :, None]) / sd[None, :, None]).astype(np.float16) for t, v in feats.items()})
    print(f"Done: {len(feats)} stimuli -> {C.CACHE_DIR / 'audio64.npz'}")


def label_timeline(segments, n=C.TRIAL_SAMPLES):
    lab = np.full(n, -1, np.int8)
    for start, end, side in segments:
        lab[start:end] = side
    return lab


# ================================================================ runtime store
class Store:
    """Memory-mapped EEG (Encoder_NODE cache), listens with label timelines, shared Mel per ear, mixture log-Mel."""

    def __init__(self, need_audio=True):
        with open(C.NODE_CACHE / "listens.json") as f:
            self.listens = json.load(f)
        for l in self.listens:                       # the split must be the one this folder declares
            want = "test" if l["trial_id"] in C.TEST_TRIALS else ("val" if l["trial_id"] in C.VAL_TRIALS else "train")
            assert l["split"] == want, (l["subject"], l["trial"], l["split"], want)
        self.subjects = sorted({l["subject"] for l in self.listens}, key=lambda s: int(s[1:]))
        self.subj_idx = {s: i for i, s in enumerate(self.subjects)}
        self.eeg = {s: np.load(C.NODE_CACHE / f"eeg_{s}.npy", mmap_mode="r") for s in self.subjects}
        npz = np.load(C.SHARED_MEL)
        self.feats = {int(k): npz[k].astype(np.float32) for k in npz.files}       # (2, 28, 7680) at 128 Hz
        self.n_feat = next(iter(self.feats.values())).shape[1]
        self.audio = None
        path = C.CACHE_DIR / "audio64.npz"
        if need_audio:
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: run python data.py")
            a = np.load(path)
            self.audio = {int(k): a[k].astype(np.float32) for k in a.files}       # (3, N_MEL, 3840)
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
        """Whole trials: eeg (B, 62, 7680); sp (B, 2, F, .) from WARMUP - 0.5 s; lab at 64 Hz over the scored
        part; audio (B, 3, N_MEL, 3840) over the whole trial."""
        warm_n, lag_n = int(C.WARMUP_S * C.EEG_FS), 2 * C.MAX_LAG
        src = eeg_from or listens
        eeg = np.stack([self.eeg[m["subject"]][m["trial"]].astype(np.float32) for m in src])
        if mirror:
            eeg = eeg[:, C.MIRROR_PERM]
        out = dict(eeg=eeg, sp=np.stack([self.feats[l["trigger"]][:, :, warm_n - lag_n:] for l in listens]),
                   lab=np.stack([l["labels"][warm_n::2] for l in listens]).astype(np.int64),
                   subj=np.array([self.subj_idx[m["subject"]] for m in src]))
        if self.audio is not None:
            out["aud"] = np.stack([self.audio[l["trigger"]] for l in listens])
        return out


class CropDataset(Dataset):
    """Random training crops: WARMUP_S of EEG, then OUT_S of scored output.

    eeg (62, warm + out) at 128 Hz; sp / sp_neg (2, F, lag + out) speech of both streams from 0.5 s before the
    output, sp_neg from >= 4 s away in the same stimulus; lab (out / 2,) attended stream at 64 Hz (-1 unknown);
    aud (3, N_MEL, (warm + out) / 2) mixture / stream-0 / stream-1 log-Mel over the whole crop; subj.
    """

    def __init__(self, store, listens, out_s, length, train=True, seed=C.SEED, side_aware=False):
        self.store, self.length, self.train, self.side_aware = store, length, train, side_aware
        self.warm_n, self.out_n, self.lag_n = int(C.WARMUP_S * C.EEG_FS), int(out_s * C.EEG_FS), 2 * C.MAX_LAG
        self.items = [l for l in listens if max(l["first"], self.warm_n) <= C.TRIAL_SAMPLES - self.out_n]
        if not self.items:
            raise ValueError("no listen is long enough for this crop length")
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng, l = self.rng, self.items[self.rng.integers(len(self.items))]
        lo, hi = max(l["first"], self.warm_n), C.TRIAL_SAMPLES - self.out_n
        o = 2 * int(rng.integers((lo + 1) // 2, hi // 2 + 1))            # even: keeps the 64 Hz grid aligned
        eeg = self.store.eeg[l["subject"]][l["trial"], :, o - self.warm_n:o + self.out_n].astype(np.float32)
        f = self.store.feats[l["trigger"]]
        sp = f[:, :, o - self.lag_n:o + self.out_n]
        cands = np.arange(self.lag_n, C.TRIAL_SAMPLES - self.out_n + 1, 2)
        cands = cands[np.abs(cands - o) >= int(C.NEG_MIN_GAP_S * C.EEG_FS)]
        c = int(rng.choice(cands))
        sp_neg = f[:, :, c - self.lag_n:c + self.out_n]
        lab = l["labels"][o:o + self.out_n:2].astype(np.int64)
        aud = None
        if self.store.audio is not None:
            aud = self.store.audio[l["trigger"]][:, :, (o - self.warm_n) // 2:(o + self.out_n) // 2]

        if self.train:                               # side-aware: keep hemispheres and stream order (0 = left)
            if not self.side_aware and rng.random() < C.MIRROR_P:
                eeg = eeg[C.MIRROR_PERM]
            eeg[rng.random(C.N_CH) < C.ELEC_DROP] = 0.0
            eeg = eeg + C.NOISE_STD * rng.standard_normal(eeg.shape).astype(np.float32)
            if not self.side_aware and rng.random() < C.PAIR_SWAP_P:
                sp, sp_neg = sp[::-1], sp_neg[::-1]
                lab = np.where(lab >= 0, 1 - lab, lab)
                if aud is not None:
                    aud = aud[[0, 2, 1]]
        out = dict(eeg=torch.from_numpy(np.ascontiguousarray(eeg)), sp=torch.from_numpy(np.ascontiguousarray(sp)),
                   sp_neg=torch.from_numpy(np.ascontiguousarray(sp_neg)), lab=torch.from_numpy(lab),
                   subj=torch.tensor(self.store.subj_idx[l["subject"]]))
        if aud is not None:
            out["aud"] = torch.from_numpy(np.ascontiguousarray(aud))
        return out


if __name__ == "__main__":
    build_audio_cache()
