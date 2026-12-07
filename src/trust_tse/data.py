"""Data of trust_tse: 8 kHz clean ears, EEG, labels, splits and window datasets.

    python data.py                    # builds cache/trust_tse/waves.npy and eeg_stats.npz (~1 min)

Task (as in the paper, fixed target per window): input = mono mixture left + right (raw levels, as presented) and the
62-ch EEG of the same 2 s; target = the clean channel of the ear the subject attended in that window (majority of the
179 / 184 marker state; windows need purity >= 0.8; the lead-in before the first marker is dropped, as in flowtse).
Channel 0 = left ear, 1 = right ear. The listens (subject x EEG trial, with offset / events / stimulus) come from
cache/sage_trust/listens.json, so the labels are identical to the SAGE-TRUST experiment and to saasdnet's trial_info.
"""
import json
import random
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import config as C

WAVES, STATS = C.CACHE_DIR / "waves.npy", C.CACHE_DIR / "eeg_stats.npz"
LISTENS, EEG_NPY = C.SRC_CACHE / "listens.json", str(C.SRC_CACHE / "eeg_{}.npy")


def audio_path(row):
    return C.AUDIO_DIR / str(row["MixFile"]).replace("mix_", "mixed_")


def build_cache():
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    stim = [r for _, r in df.iterrows() if audio_path(r).exists()]      # same order / index as listens.json "stim"
    if not WAVES.exists():
        waves = []
        for r in stim:
            x, fs = sf.read(str(audio_path(r)), always_2d=True, dtype="float32")
            g = gcd(int(fs), C.SR)
            waves.append(resample_poly(x, C.SR // g, int(fs) // g, axis=0).astype(np.float32).T[:, :60 * C.SR])
        np.save(WAVES, np.stack(waves))
        print(f"saved {WAVES.name} {np.stack(waves).shape}  (stimuli x ears x samples @ {C.SR} Hz)")
    if not STATS.exists():
        st = {}
        for s in sorted({l["subject"] for l in json.loads(LISTENS.read_text())}):
            e = np.load(EEG_NPY.format(s), mmap_mode="r")                 # (60, 62, 7680)
            m = np.mean([np.asarray(e[k], np.float64).mean(1) for k in range(e.shape[0])], axis=0)
            v = np.mean([((np.asarray(e[k], np.float64) - m[:, None]) ** 2).mean(1) for k in range(e.shape[0])], axis=0)
            st[s + "_mean"], st[s + "_std"] = m.astype(np.float32), np.sqrt(v).astype(np.float32) + 1e-6
        np.savez(STATS, **st)
        print(f"saved {STATS.name}: per-subject, per-channel mean / std")


def load_records():
    """-> list of listens, each with eeg memmap (60,62,7680), per-channel stats, prefix sums of the left-attended state."""
    waves, stats = np.load(WAVES), np.load(STATS)
    eeg_cache, out = {}, []
    for l in json.loads(LISTENS.read_text()):
        s = l["subject"]
        if s not in eeg_cache:
            eeg_cache[s] = np.load(EEG_NPY.format(s), mmap_mode="r")
        gate = np.zeros(C.TRIAL, np.float32)
        for t, st in l["events"]:                                          # a marker holds until the next one
            gate[t:] = st
        l.update(cs=np.concatenate([[0.0], np.cumsum(gate)]), t0=int(l["events"][0][0]), eeg=eeg_cache[s],
                 mean=stats[s + "_mean"], std=stats[s + "_std"], waves=waves)
        out.append(l)
    return out


def make_split(listens):
    """TSE protocol: split by StimList TrialID (identical for all subjects): no test / val stimulus is heard in training."""
    tr, va, te = [], [], []
    for l in listens:
        (va if l["trial_id"] in C.SPLIT_VAL else te if l["trial_id"] in C.SPLIT_TEST else tr).append(l)
    return tr, va, te


def window_pool(listens, cfg, hop_s):
    """[(listen index, EEG start sample, left?, purity)] for every window of the listens with purity >= cfg.purity."""
    W, hop, pool = cfg.win, int(round(hop_s * C.FS)), []
    for i, l in enumerate(listens):
        for s in range(max(l["t0"], l["offset"]), C.TRIAL - W + 1, hop):
            p = (l["cs"][s + W] - l["cs"][s]) / W
            if max(p, 1 - p) >= cfg.purity:
                pool.append((i, s, int(p >= 0.5), float(max(p, 1 - p))))
    return pool


class Windows(Dataset):
    """item: eeg (62, 256) z-scored per subject-channel; mix, s_att, s_ign (16000,) @ 8 kHz; left (1 = attended left).
    neg=True adds `neg` (n_neg, 16000): ATTENDED-SPEAKER NEGATIVES = other, non-overlapping windows of the attended
    talker's channel of the same stimulus (= the same listen), so trial identity cannot separate them from the positive.
    eeg_mode: normal | shuffle (EEG of the same trial >= 28 s away, the paper's test-time shuffle) | zero."""

    def __init__(self, listens, pool, cfg, neg=False, eeg_mode="normal"):
        self.l, self.pool, self.cfg, self.neg, self.mode = listens, pool, cfg, neg, eeg_mode
        self.cand = np.arange(0, C.TRIAL - cfg.win + 1, C.FS // 4)       # negative start candidates, 0.25 s grid

    def __len__(self):
        return len(self.pool)

    def wave(self, l, ch, s):
        a = int(round((s - l["offset"]) * C.SR / C.FS))
        return l["waves"][l["stim"], ch, a:a + self.cfg.wav]

    def __getitem__(self, i):
        li, s, left, pur = self.pool[i]
        l, W = self.l[li], self.cfg.win
        se = (s + 30 * C.FS) % (C.TRIAL - W + 1) if self.mode == "shuffle" else s
        eeg = (np.array(l["eeg"][l["trial"], :, se:se + W]) - l["mean"][:, None]) / l["std"][:, None]
        eeg = np.zeros_like(eeg) if self.mode == "zero" else np.clip(eeg, -10, 10)
        att, ign = (0, 1) if left else (1, 0)
        a, b = self.wave(l, att, s), self.wave(l, ign, s)
        out = dict(eeg=torch.from_numpy(eeg.astype(np.float32)), mix=torch.from_numpy(a + b), s_att=torch.from_numpy(a.copy()),
                   s_ign=torch.from_numpy(b.copy()), left=left, listen=li)
        if self.neg:
            cand = self.cand[np.abs(self.cand - s) >= W]
            picks = random.sample(list(cand), self.cfg.n_neg)
            out["neg"] = torch.from_numpy(np.stack([self.wave(l, att, int(p)) for p in picks]))
        return out


if __name__ == "__main__":
    build_cache()
    cfg = C.Cfg()
    recs = load_records()
    tr, va, te = make_split(recs)
    for n, ls, h in (("train", tr, cfg.hop_train_s), ("val", va, cfg.hop_val_s), ("test", te, cfg.hop_test_s)):
        p = window_pool(ls, cfg, h)
        print(f"{n}: {len(ls)} listens, {len(p)} windows (hop {h} s, purity >= {cfg.purity}), left fraction {np.mean([q[2] for q in p]):.3f}")
