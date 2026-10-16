"""
Streaming datasets.

A *stream* = the chronological window sequence of one trial (starting at the first attention event).
Train items : chunks of CHUNK_LEN consecutive windows (TBPTT); the first WARMUP windows of a chunk that
              does not start at the stream start are masked out of the loss (label -100).
Eval items  : whole streams, state carried from the first window to the last (true streaming inference).
Splits      : by stimulus (trigger code), 8:1:1, identical for every subject (as in the paper).
"""

import os
import pickle
import random
from collections import deque

import numpy as np
import torch
from torch.utils.data import Dataset

from saasd_data import stream_windows


def load_cache(cache_dir):
    with open(os.path.join(cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    z = np.load(os.path.join(cache_dir, "audio_feats.npz"))
    audio = {k: z[k] for k in z.files}
    return meta, audio


def build_streams(meta, audio, subjects, win, stride):
    streams = []
    for si, s in enumerate(subjects):
        if s not in meta["subjects"]:
            continue
        m = meta["subjects"][s]
        for t in m["trials"]:
            if t["code"] not in audio:
                continue
            starts, labels, purity = stream_windows(t["segments"], m["n_samples"], win, stride)
            if len(starts) == 0:
                continue
            streams.append({"subject": s, "subj_idx": si, "trial": t["trial"], "code": t["code"],
                            "offset": t["offset"], "starts": starts, "labels": labels, "purity": purity})
    return streams


def split_codes(codes, seed, train_frac, val_frac):
    codes = sorted(set(codes), key=int)
    random.Random(seed).shuffle(codes)
    n = len(codes)
    ntr, nva = int(round(n * train_frac)), int(round(n * val_frac))
    return set(codes[:ntr]), set(codes[ntr:ntr + nva]), set(codes[ntr + nva:])


def chunk_index(streams, chunk_len, warmup):
    idx = []
    step = max(chunk_len - warmup, 1)
    for si, st in enumerate(streams):
        L = len(st["starts"])
        for a in range(0, L, step):
            if a > 0 and a + warmup >= L:      # would contain nothing but warm-up
                break
            idx.append((si, a, min(a + chunk_len, L), warmup if a > 0 else 0))
    return idx


def window_index(streams):
    """Every window as its own item (stage 1: isolated-window training)."""
    return [(si, a, a + 1, 0) for si, st in enumerate(streams) for a in range(len(st["starts"]))]


def stream_index(streams):
    return [(si, 0, len(st["starts"]), 0) for si, st in enumerate(streams)]


def _slice_audio(feats, a, win):
    """feats (2, D, T_total); returns (2, D, win), zero-padded if the slice leaves the array."""
    Tt = feats.shape[2]
    out = np.zeros((feats.shape[0], feats.shape[1], win), dtype=np.float32)
    lo, hi = max(a, 0), min(a + win, Tt)
    if hi > lo:
        out[:, :, lo - a:hi - a] = feats[:, :, lo:hi]
    return out


class StreamDataset(Dataset):
    def __init__(self, streams, index, cache_dir, audio, win, min_purity=0.0):
        self.min_purity = min_purity        # training only: windows straddling a switch get no loss
        self.streams, self.index, self.cache_dir = streams, index, cache_dir
        self.audio, self.win = audio, win
        self._eeg = {}

    def _get_eeg(self, subject):
        if subject not in self._eeg:     # opened lazily so DataLoader workers get their own handles
            self._eeg[subject] = np.load(os.path.join(self.cache_dir, f"{subject}_bands.npy"), mmap_mode="r")
        return self._eeg[subject]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, a, b, warm = self.index[i]
        return self._load(si, a, b, warm)

    def _load(self, si, a, b, warm):
        st = self.streams[si]
        starts = st["starts"][a:b]
        labels = st["labels"][a:b].copy()
        if self.min_purity > 0:
            labels[st["purity"][a:b] < self.min_purity] = -100
        if warm > 0:
            labels[:warm] = -100
        trial = self._get_eeg(st["subject"])[st["trial"] - 1]                      # (N, C, Tt) float16
        eeg = np.stack([trial[:, :, s:s + self.win] for s in starts]).astype(np.float32)
        feats = self.audio[st["code"]]
        sp = np.stack([_slice_audio(feats, int(s) - st["offset"], self.win) for s in starts])
        return {"eeg": torch.from_numpy(eeg), "speech": torch.from_numpy(sp),
                "labels": torch.from_numpy(labels.astype(np.int64)), "subj": st["subj_idx"]}


def collate(batch):
    Lmax = max(b["labels"].shape[0] for b in batch)
    B = len(batch)
    e0, s0 = batch[0]["eeg"], batch[0]["speech"]
    eeg = torch.zeros(B, Lmax, *e0.shape[1:])
    speech = torch.zeros(B, Lmax, *s0.shape[1:])
    labels = torch.full((B, Lmax), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["labels"].shape[0]
        eeg[i, :L], speech[i, :L], labels[i, :L] = b["eeg"], b["speech"], b["labels"]
    subj = torch.tensor([b["subj"] for b in batch], dtype=torch.long)
    return eeg, speech, labels, subj


def explicit_split(split, codes):
    """split = {"train": [...], "val": [...], "test": [...]} stimulus codes -> three sets, after sanity checks."""
    tr, va, te = (set(split[k]) for k in ("train", "val", "test"))
    if tr & va or tr & te or va & te:
        raise ValueError("SPLIT: a stimulus appears in more than one of train / val / test")
    missing = set(codes) - (tr | va | te)
    if missing:
        raise ValueError(f"SPLIT: stimuli {sorted(missing, key=int)} are in the data but in no split")
    return tr, va, te


def build_datasets(cache_dir, subjects, win, stride, chunk_len, warmup, split_seed, train_frac, val_frac,
                   min_purity=0.0, split=None):
    """split: explicit {"train"/"val"/"test": [codes]} (saasd_config.SPLIT); None = seeded 8:1:1 shuffle."""
    meta, audio = load_cache(cache_dir)
    streams = build_streams(meta, audio, subjects, win, stride)
    if not streams:
        raise RuntimeError("No usable streams - did prepare_data.py run successfully?")
    codes = [s["code"] for s in streams]
    tr, va, te = (explicit_split(split, codes) if split is not None
                  else split_codes(codes, split_seed, train_frac, val_frac))
    parts = {k: [s for s in streams if s["code"] in codes] for k, codes in (("train", tr), ("val", va), ("test", te))}
    ds = {
        "train": StreamDataset(parts["train"], chunk_index(parts["train"], chunk_len, warmup), cache_dir, audio, win, min_purity),
        "train_win": StreamDataset(parts["train"], window_index(parts["train"]), cache_dir, audio, win, min_purity),
        "val": StreamDataset(parts["val"], stream_index(parts["val"]), cache_dir, audio, win),
        "test": StreamDataset(parts["test"], stream_index(parts["test"]), cache_dir, audio, win),
    }
    first = next(iter(meta["subjects"].values()))
    info = {"n_bands": len(meta["bands"]), "n_channels": first["n_channels"], "speech_dim": meta["speech_dim"],
            "n_streams": {k: len(v) for k, v in parts.items()},
            "n_windows": {k: int(sum(len(s["starts"]) for s in v)) for k, v in parts.items()},
            "split_codes": {"train": sorted(tr, key=int), "val": sorted(va, key=int), "test": sorted(te, key=int)}}
    return ds, info


# ---------------------------------------------------------------------------------------------
# Multi-stream truncated BPTT (paper, Stage 2/3): B parallel trial streams, K windows per step,
# the state is carried from step to step (detached) and zero-initialised whenever a slot starts
# a new trial; the first W windows of every trial are warm-up and excluded from the loss.
# ---------------------------------------------------------------------------------------------
def make_tbptt_schedule(streams, n_slots, K, rng):
    """List of steps; each step = n_slots entries (stream_idx, a, b, is_new_stream) or None (idle slot)."""
    order = list(range(len(streams)))
    rng.shuffle(order)
    queue = deque(order)
    slots = [None] * n_slots
    steps = []
    while True:
        entries, active = [], False
        for k in range(n_slots):
            if slots[k] is None and queue:
                slots[k] = [queue.popleft(), 0]
            if slots[k] is None:
                entries.append(None)
                continue
            si, pos = slots[k]
            L = len(streams[si]["starts"])
            end = min(pos + K, L)
            entries.append((si, pos, end, pos == 0))
            active = True
            slots[k] = None if end >= L else [si, end]
        if not active:
            break
        steps.append(entries)
    return steps


class TBPTTStepDataset(Dataset):
    """One item = one whole TBPTT step: (eeg, speech, labels, subj, reset)."""

    def __init__(self, base, schedule, warmup):
        self.base, self.schedule, self.warmup = base, schedule, warmup

    def __len__(self):
        return len(self.schedule)

    def __getitem__(self, i):
        items, reset = [], []
        for ent in self.schedule[i]:
            if ent is None:                                  # idle slot at the end of an epoch: fully masked
                it = self.base._load(0, 0, 1, 0)
                it["labels"][:] = -100
                reset.append(False)
            else:
                si, a, b, new = ent
                it = self.base._load(si, a, b, max(0, self.warmup - a))
                reset.append(new)
            items.append(it)
        eeg, speech, labels, subj = collate(items)
        return eeg, speech, labels, subj, torch.tensor(reset, dtype=torch.bool)
