"""
Data for SGAD on the left/right AASD dataset.

  * EEG: the 5-sub-band cache written by ../saasdnet/prepare_data.py (delta, theta, alpha, beta, low-gamma at
    128 Hz, each z-scored per channel), built from the released preprocessed AASD MAT files. Those are already
    re-referenced to the average of the left and right mastoids (as the paper requires), FIR band-passed at
    0.1-45 Hz and downsampled to 128 Hz; the two mastoid electrodes are removed after re-referencing, leaving
    62 of the 64 recorded channels. Because of the 45 Hz upper edge, the low-gamma band is effectively 30-45 Hz
    rather than the paper's 30-50 Hz.
  * Speech: per-ear features at 128 Hz - by default the 28-band Mel spectrogram (cache/audio_feats.npz from
    ../saasdnet/prepare_data.py), or the paper's wav2vec 2.0 layer-14 PCA-64 features (extract_w2v.py).
  * A *stream* = the chronological window sequence of one trial, starting at the first annotated attention event
    (1.0 s windows, 0.2 s step). Window label = dominant attention state in the window (paper Sec. 3.1).
  * Evaluation protocols (paper Sec. 3.2). Every AASD trial uses the same male/female speaker pair, so the
    speaker-pair protocols LOSpO / LOSSO cannot be built; the other four are:
        loto  : leave-one-trial-out, 3-fold random trial partition per subject   (subject seen, audio seen)
        loao  : leave-one-audio-out, 3 folds of stimuli shared by all subjects   (subject seen, audio unseen)
        si    : subject-independent, 18 subjects x 3 audio partitions = 54 folds; one model per fold
                (trained on the other subjects, without the fold's audio partition - the AASD analogue of the
                paper's budget-matching rule) is tested twice:
                  loso  : held-out subject, audio partitions seen in training
                  losao : held-out subject, the withheld audio partition
    For every protocol five trials per training subject are reserved for validation.
  * EEGStore keeps all band-passed EEG and speech features on the GPU and cuts windows by indexing an
    unfold() view.
"""

import os
import pickle
import random

import numpy as np
import torch


# ------------------------------------------------------------------ cache + streams
def load_cache(cache_dir, speech_file):
    """meta.pkl (switch segments, offsets) from the shared EEG cache + the wav2vec speech features."""
    with open(os.path.join(cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    if not os.path.exists(speech_file):
        raise FileNotFoundError(f"{speech_file} missing - run ../saasdnet/prepare_data.py (Mel) or "
                                "extract_w2v.py (wav2vec) first")
    z = np.load(speech_file)
    return meta, {k: z[k] for k in z.files}


def window_labels(segments, n_samples, win, step):
    """-> starts, labels (dominant label), purity (fraction of the window carrying it; reported only)."""
    if not segments:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    lab = -np.ones(n_samples, dtype=np.int8)
    for s, e, l in segments:
        lab[s:e] = l
    starts, labels, purity = [], [], []
    for pos in range(segments[0][0], n_samples - win + 1, step):
        seg = lab[pos:pos + win]
        seg = seg[seg >= 0]
        if len(seg):
            cnt = np.bincount(seg, minlength=2)
            starts.append(pos)
            labels.append(int(cnt.argmax()))
            purity.append(cnt.max() / cnt.sum())
    return np.asarray(starts, int), np.asarray(labels, int), np.asarray(purity, np.float32)


def build_streams(meta, audio, subjects, win, step):
    streams = []
    for si, s in enumerate(subjects):
        if s not in meta["subjects"]:
            continue
        m = meta["subjects"][s]
        for t in m["trials"]:
            if t["code"] not in audio:
                continue
            starts, labels, purity = window_labels(t["segments"], m["n_samples"], win, step)
            if len(starts) < 3:
                continue
            streams.append({"subject": s, "subj_idx": si, "trial": t["trial"], "code": t["code"],
                            "offset": t["offset"], "starts": starts, "labels": labels, "purity": purity})
    return streams


# ------------------------------------------------------------------ protocols
def _shuffled(items, seed):
    items = list(items)
    random.Random(seed).shuffle(items)
    return items


def _folds(items, k):
    return [items[i::k] for i in range(k)]


def _val_trials(streams, idx, n_val, seed):
    """Mark n_val random trials per subject (among `idx`) as validation."""
    by_subj = {}
    for i in idx:
        by_subj.setdefault(streams[i]["subject"], []).append(i)
    for subj, ii in by_subj.items():
        for i in _shuffled(ii, seed + int(subj[1:]))[:n_val]:
            streams[i]["split"] = "val"


def assign_splits(streams, protocol, fold, cfg):
    """Sets stream["split"] in {"train", "val", "test", "test_losao", None}; returns a description."""
    seed = cfg.SPLIT_SEED
    codes = sorted({s["code"] for s in streams}, key=int)
    subjects = sorted({s["subject"] for s in streams}, key=lambda x: int(x[1:]))
    audio_folds = _folds(_shuffled(codes, seed), cfg.N_AUDIO_FOLDS)
    for s in streams:
        s["split"] = None

    if protocol == "loto":
        by_subj = {}
        for i, s in enumerate(streams):
            by_subj.setdefault(s["subject"], []).append(i)
        train = []
        for subj, idx in by_subj.items():
            te = set(_folds(_shuffled(idx, seed + int(subj[1:])), cfg.N_AUDIO_FOLDS)[fold])
            for i in idx:
                streams[i]["split"] = "test" if i in te else "train"
            train += [i for i in idx if i not in te]
        _val_trials(streams, train, cfg.N_VAL_TRIALS, seed + 100 + fold)
        return f"loto fold {fold}: random third of every subject's trials held out"

    if protocol == "loao":
        te = set(audio_folds[fold])
        train = []
        for i, s in enumerate(streams):
            s["split"] = "test" if s["code"] in te else "train"
            if s["split"] == "train":
                train.append(i)
        _val_trials(streams, train, cfg.N_VAL_TRIALS, seed + 100 + fold)
        return f"loao fold {fold}: {len(te)} stimuli held out for every subject"

    if protocol == "si":
        subj, a = subjects[fold // cfg.N_AUDIO_FOLDS], fold % cfg.N_AUDIO_FOLDS
        held = set(audio_folds[a])
        train = []
        for i, s in enumerate(streams):
            if s["subject"] == subj:
                s["split"] = "test_losao" if s["code"] in held else "test"
            elif s["code"] not in held:
                s["split"] = "train"
                train.append(i)
        _val_trials(streams, train, cfg.N_VAL_TRIALS, seed + 100 + fold)
        return f"si fold {fold}: test subject {subj}, audio partition {a} withheld from training"

    raise ValueError(protocol)


def n_folds(protocol, cfg):
    return {"loto": cfg.N_AUDIO_FOLDS, "loao": cfg.N_AUDIO_FOLDS,
            "si": len(cfg.SUBJECTS) * cfg.N_AUDIO_FOLDS}[protocol]


# ------------------------------------------------------------------ GPU store
class EEGStore:
    """All trials used by `streams` on the GPU; windows are cut by indexing unfold() views. If the EEG does not fit
    on the GPU (shared card), it is kept in pinned CPU memory instead and each batch is copied over (same values,
    slower). eeg_on_cpu=True forces that."""

    def __init__(self, cache_dir, streams, audio, win, device, eeg_on_cpu=False):
        self.win, self.device = win, device
        self.row = {}
        by_subj = {}
        for s in streams:
            by_subj.setdefault(s["subject"], set()).add(s["trial"])
        if not by_subj:
            raise ValueError("EEGStore needs at least one stream")
        load = lambda subj: np.load(os.path.join(cache_dir, f"{subj}_bands.npy"), mmap_mode="r")
        n = sum(len(v) for v in by_subj.values())
        shape = load(next(iter(by_subj))).shape[1:]                                  # (N, C, T)
        self.eeg = None
        if not eeg_on_cpu and torch.device(device).type == "cuda":
            try:
                self.eeg = torch.empty((n,) + shape, dtype=torch.float16, device=device)     # (R, N, C, T)
            except torch.OutOfMemoryError:
                print(f"EEGStore: {n * np.prod(shape) * 2 / 2**30:.1f} GiB of EEG does not fit on the GPU - "
                      "keeping it in CPU memory", flush=True)
        if self.eeg is None:
            self.eeg = torch.empty((n,) + shape, dtype=torch.float16, pin_memory=torch.cuda.is_available())
        self.eeg_device = self.eeg.device
        for subj, trials in by_subj.items():                                         # one trial at a time:
            arr = load(subj)                                                         # low host-RAM peak
            for t in sorted(trials):
                r = self.row[(subj, t)] = len(self.row)
                self.eeg[r] = torch.from_numpy(np.array(arr[t - 1]))
        self.eeg_u = self.eeg.unfold(-1, win, 1)                                     # (R, N, C, T-win+1, win)
        self.codes = sorted(audio, key=int)
        self.code_idx = {c: i for i, c in enumerate(self.codes)}
        sp = torch.from_numpy(np.stack([audio[c] for c in self.codes])).float()      # (K, 2, Ds, T)
        self.pad = win + 64
        sp = torch.nn.functional.pad(sp, (self.pad, self.pad))
        self.speech = sp.to(device)
        self.speech_u = self.speech.unfold(-1, win, 1)                                # (K, 2, Ds, T', win)
        self.n_bands, self.n_ch = self.eeg.shape[1], self.eeg.shape[2]
        self.speech_dim = self.speech.shape[2]

    def gather(self, rows, starts, codes, offsets):
        """LongTensors (B,) on device -> eeg (B, N, C, win) float32, speech (B, 2, Ds, win)."""
        if self.eeg_device != torch.device(self.device) and self.eeg_device.type == "cpu":
            eeg = self.eeg_u[rows.cpu(), :, :, starts.cpu()].pin_memory().to(self.device, non_blocking=True).float()
        else:
            eeg = self.eeg_u[rows, :, :, starts].float()
        sp = self.speech_u[codes, :, :, starts - offsets + self.pad]
        return eeg, sp


class WindowIndex:
    """Flat per-window index of a set of streams (all LongTensors on device)."""

    def __init__(self, store, streams):
        rows, starts, codes, offs, labels, purity, sid, pos, subj = ([] for _ in range(9))
        for k, s in enumerate(streams):
            L = len(s["starts"])
            rows.append(np.full(L, store.row[(s["subject"], s["trial"])]))
            starts.append(s["starts"])
            codes.append(np.full(L, store.code_idx[s["code"]]))
            offs.append(np.full(L, s["offset"]))
            labels.append(s["labels"])
            purity.append(s["purity"])
            sid.append(np.full(L, k))
            pos.append(np.arange(L))
            subj.append(np.full(L, s["subj_idx"]))
        cat = lambda x, dt=torch.long: torch.as_tensor(np.concatenate(x), dtype=dt, device=store.device)
        self.rows, self.starts, self.codes, self.offs = cat(rows), cat(starts), cat(codes), cat(offs)
        self.labels, self.purity = cat(labels), cat(purity, torch.float32)
        self.sid, self.pos, self.subj = cat(sid), cat(pos), cat(subj)
        self.n = len(self.labels)

    def batch(self, store, idx):
        eeg, sp = store.gather(self.rows[idx], self.starts[idx], self.codes[idx], self.offs[idx])
        return eeg, sp, self.labels[idx], self.purity[idx]
