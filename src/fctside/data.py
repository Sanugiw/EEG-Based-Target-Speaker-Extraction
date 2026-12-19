"""Listens, EEG, balanced speech and training crops (read-only caches shared with NODE_V2 / switch_tse).

    listens   cache/Encoder_NODE/listens.json: subject x EEG trial, StimList split, attention segments (0 = left)
    EEG       cache/Encoder_NODE/eeg_S<n>.npy (60, 62, 7680): 0.5-32 Hz, per-trial z-scored, Euclidean-aligned
    speech    cache/switch_tse/v2/mel_norm.npz: 28-band log-Mel of the LOUDNESS-NORMALISED talkers (row 0 = left)
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset

import config as C


def load_listens():
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    for l in listens:
        lab = np.full(C.TRIAL_SAMPLES, -1, np.int8)
        for a, b, side in l["segments"]:
            lab[a:b] = side
        l["labels"] = lab
        l["first"] = int(np.flatnonzero(lab >= 0)[0])
    return listens


class Store:
    def __init__(self, listens):
        self.subjects = sorted({l["subject"] for l in listens}, key=lambda s: int(s[1:]))
        self.subj_idx = {s: i for i, s in enumerate(self.subjects)}
        self.eeg = {s: np.load(C.NODE_CACHE / f"eeg_{s}.npy", mmap_mode="r") for s in self.subjects}
        z = np.load(C.MEL_NORM)
        self.mel = {k: z[k].astype(np.float32) for k in z.files}


class Crops(Dataset):
    """eeg (62, warm + out); sp / sp_neg (2, 28, lag + out) both talkers from 0.5 s before the output (sp_neg >= 4 s
    away, same stimulus); lab (out / 2,) attended STREAM at 64 Hz; ear (out / 2,) attended EAR (0 = left); subj."""

    def __init__(self, store, listens, length, seed=C.SEED):
        self.store, self.length = store, length
        self.warm_n, self.out_n, self.lag_n = int(C.WARMUP_S * C.EEG_FS), int(C.OUT_S * C.EEG_FS), 2 * C.MAX_LAG
        self.items = [l for l in listens if max(l["first"], self.warm_n) <= C.TRIAL_SAMPLES - self.out_n]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng, l = self.rng, self.items[self.rng.integers(len(self.items))]
        lo, hi = max(l["first"], self.warm_n), C.TRIAL_SAMPLES - self.out_n
        o = 2 * int(rng.integers((lo + 1) // 2, hi // 2 + 1))            # even: keeps the 64 Hz grid aligned
        eeg = self.store.eeg[l["subject"]][l["trial"], :, o - self.warm_n:o + self.out_n].astype(np.float32)
        f = self.store.mel[l["mix_file"]]
        sp = f[:, :, o - self.lag_n:o + self.out_n]
        cands = np.arange(self.lag_n, C.TRIAL_SAMPLES - self.out_n + 1, 2)
        cands = cands[np.abs(cands - o) >= int(C.NEG_MIN_GAP_S * C.EEG_FS)]
        c = int(rng.choice(cands))
        sp_neg = f[:, :, c - self.lag_n:c + self.out_n]
        ear = l["labels"][o:o + self.out_n:2].astype(np.int64)
        lab = ear.copy()
        eeg[rng.random(C.N_CH) < C.ELEC_DROP] = 0.0                   # no mirroring: hemispheres are kept
        eeg = eeg + C.NOISE_STD * rng.standard_normal(eeg.shape).astype(np.float32)
        if rng.random() < C.PAIR_SWAP_P:                                # stream order carries no side
            sp, sp_neg = sp[::-1], sp_neg[::-1]
            lab = np.where(lab >= 0, 1 - lab, lab)
        t = lambda v: torch.from_numpy(np.ascontiguousarray(v))
        return dict(eeg=t(eeg), sp=t(sp), sp_neg=t(sp_neg), lab=t(lab), ear=t(ear),
                    subj=torch.tensor(self.store.subj_idx[l["subject"]]))


def full_batch(store, listens, mirror=False):
    """Whole trials: eeg (B, 62, 7680), sp (B, 2, 28, 7680 - 2 s + 0.5 s) from 0.5 s before the scored part,
    lab (B, 3712) attended ear = stream (0 = left; streams in left / right order), subj."""
    warm_n, lag_n = int(C.WARMUP_S * C.EEG_FS), 2 * C.MAX_LAG
    eeg = np.stack([store.eeg[l["subject"]][l["trial"]].astype(np.float32) for l in listens])
    if mirror:
        eeg = eeg[:, C.MIRROR_PERM]
    sp = np.stack([store.mel[l["mix_file"]][:, :, warm_n - lag_n:] for l in listens])
    lab = np.stack([l["labels"][warm_n::2] for l in listens]).astype(np.int64)
    subj = np.array([store.subj_idx[l["subject"]] for l in listens])
    return eeg, sp, lab, subj
