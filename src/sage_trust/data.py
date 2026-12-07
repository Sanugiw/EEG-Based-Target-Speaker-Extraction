"""Data for SAGE-TRUST: cache, labels, splits and the EEG / attended-speech windows.

    python data.py            # build cache/sage_trust (eeg_S*.npy, mel.npy, listens.json); ~2-3 min, ~2.2 GB
    python data.py --force

What the two arms read:
  baseline (plain SAGE)  eeg window + dense left/right gate target                       -> audio=False
  TRUST stage 1 / 2      the same + log-mel of the ATTENDED stream, the IGNORED stream and
                         (stage 1 only) n_neg attended-stream negatives of the same listen -> audio=True

ATTENDED STREAM = per mel frame, the clean audio channel of the ear the subject attended at that moment
(channel 0 = left ear, 1 = right ear; the attention state is the same 179 / 184 marker state that is the gate
target); the ignored stream is the other ear. A window that contains a switch therefore has a spliced stream.
"""
import argparse
import json
import random
from math import gcd

import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import config as C

EEG_NPY = C.CACHE_DIR / "eeg_{}.npy"        # (60 trials, 62 ch, 7680) float32, raw like src/sage/sage.ipynb
MEL_NPY = C.CACHE_DIR / "mel.npy"           # (n_stim, 2 ears, frames, 80) float16, standardised log-mel
LISTENS = C.CACHE_DIR / "listens.json"
FLOOR = C.CACHE_DIR / "mel_floor.txt"


# ============================================================================ labels (as in sage.ipynb)
def load_stimlist():
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def event_code(value):
    value = np.asarray(value).squeeze()
    return int(float(str(value.item() if value.ndim == 0 else value).strip()))


def trial_events(subj):
    """-> EEG array (62, 7680, 60) and per trial [(code, sample)] sorted by time (samples from trial start)."""
    eeg = sio.loadmat(str(C.EEG_DIR / subj / f"{subj}.mat"), squeeze_me=True, struct_as_record=False)["EEG_new"]
    data = np.asarray(eeg.data, dtype=np.float32)
    if data.shape[:2] != (C.N_CH, C.TRIAL_SAMPLES):
        raise ValueError(f"{subj}: EEG_new.data is {data.shape}, expected (62, 7680, trials)")
    ev = [[] for _ in range(data.shape[2])]
    for row in np.atleast_2d(np.asarray(eeg.event, dtype=object)):
        k = int(np.asarray(row[4]).squeeze()) - 1
        ev[k].append((event_code(row[0]), int(round(float(np.asarray(row[1]).squeeze()) - 1 - k * C.TRIAL_SAMPLES))))
    return data, [sorted(e, key=lambda x: x[1]) for e in ev]


def attention_state(events, debounce_s):
    """SAGE's dense target of one trial: gate[t] = 1 left / 0 right, a marker holds until the next one, the
    lead-in before the first marker is the opposite of the first marker (notebook build_dense_targets).
    Returns (cleaned [(sample, state)], gate (7680,), switch_points) or None when the trial has no marker."""
    marks = [(t, C.LABEL_CODES[c], c) for c, t in events if c in C.LABEL_CODES and 0 <= t < C.TRIAL_SAMPLES]
    deb, clean = int(round(debounce_s * C.FS)), []
    for m in marks:
        if clean and m[2] == clean[-1][2] and m[0] - clean[-1][0] <= deb:
            continue
        clean.append(m)
    if not clean:
        return None
    gate = np.full(C.TRIAL_SAMPLES, 1.0 - clean[0][1], np.float32)
    prev, sw = 1.0 - clean[0][1], []
    for t, s, _ in clean:
        gate[t:] = s
        if s != prev:
            sw.append(t)
        prev = s
    return [(t, s) for t, s, _ in clean], gate, sw


# ============================================================================ cache
def audio_path(row):
    return C.AUDIO_DIR / str(row["MixFile"]).replace("mix_", "mixed_")


def stereo_mel(path):
    """(2, frames, 80) log-mel (dB) of the left / right talker; each ear is RMS-normalised first so the file-set
    level differences of the release (CLAUDE.md: some female talkers ~7 dB quieter) cannot be a cue."""
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    g = gcd(int(fs), C.AUDIO_SR)
    x = resample_poly(x, C.AUDIO_SR // g, int(fs) // g, axis=0).astype(np.float32).T
    x = x / (np.sqrt((x ** 2).mean(axis=1, keepdims=True)) + 1e-8) * 0.05
    mel = torchaudio.transforms.MelSpectrogram(C.AUDIO_SR, C.MEL_NFFT, C.MEL_NFFT, C.MEL_HOP, n_mels=C.MEL_BINS, power=2.0)
    db = torchaudio.transforms.AmplitudeToDB("power", top_db=80.0)(mel(torch.from_numpy(x)))
    return db.transpose(1, 2).numpy()


def build_cache(force=False):
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stim = [r for _, r in load_stimlist().iterrows() if audio_path(r).exists()]
    trig2row = {int(r["Trigger"]): i for i, r in enumerate(stim)}
    if force or not MEL_NPY.exists():
        mels = [stereo_mel(audio_path(r)) for r in stim]
        n = min(m.shape[1] for m in mels)
        mel = np.stack([m[:, :n] for m in mels])
        mel = ((mel - mel.mean()) / mel.std()).astype(np.float16)       # one global standardisation
        np.save(MEL_NPY, mel)
        FLOOR.write_text(str(float(mel.min())))                          # value of 'no audio yet / audio over'
        print(f"saved {MEL_NPY.name} {mel.shape} (stimuli x ears x frames x mel bins)")
    listens = []
    for subj in C.SUBJECTS:
        try:
            data, ev = trial_events(subj)
        except Exception as ex:                      # S4.mat of this checkout is corrupt (zlib checksum error)
            print(f"  [WARN] {subj}: cannot read {subj}.mat ({type(ex).__name__}: {ex}); subject SKIPPED")
            continue
        np.save(str(EEG_NPY).format(subj), np.ascontiguousarray(data.transpose(2, 0, 1)))
        for k, e in enumerate(ev):
            trig = next((t for t in (c for c, _ in e) if t in trig2row), None)
            st = attention_state(e, C.Cfg().debounce_s)
            if trig is None or st is None:
                print(f"  [warn] {subj} trial {k + 1}: {'no stimulus trigger' if trig is None else 'no 179/184 marker'}, dropped")
                continue
            t0 = next(t for c, t in e if c == trig)
            listens.append(dict(subject=subj, trial=k, trigger=trig, trial_id=int(stim[trig2row[trig]]["TrialID"]),
                                stim=trig2row[trig], offset=t0 if 0 <= t0 <= C.MAX_START_OFFSET else 0,
                                events=st[0]))
        print(f"  {subj}: {sum(l['subject'] == subj for l in listens)} labelled listens")
    LISTENS.write_text(json.dumps(listens))
    print(f"saved {LISTENS.name}: {len(listens)} listens")



# ============================================================================ records + splits
def load_records(subjects=None):
    """{subject: dict(eeg=(60,62,7680) memmap, listens=[...])}; every listen gets its dense gate / switch points."""
    mel, floor = np.load(MEL_NPY, mmap_mode="r"), float(FLOOR.read_text())
    recs = {}
    for l in json.loads(LISTENS.read_text()):
        if subjects and l["subject"] not in subjects:
            continue
        r = recs.setdefault(l["subject"], dict(eeg=np.load(str(EEG_NPY).format(l["subject"]), mmap_mode="r"), listens=[]))
        _, l["gate"], l["switch_points"] = attention_state([(179 if s else 184, t) for t, s in l["events"]], 0.0)
        l["cs"] = np.concatenate([[0.0], np.cumsum(l["gate"])])            # prefix sums: window ear in O(1)
        l["subject_eeg"] = r["eeg"]
        l["mel"], l["floor"] = mel, floor
        r["listens"].append(l)
    return recs


def make_split(recs, mode, seed):
    """-> (train, val, test) lists of listens.
    trial     : per subject a random 80/10/10 trial split with default_rng(seed) (exactly src/sage/sage.ipynb);
                a stimulus can appear in train for another subject (and S8-S11 heard stimuli twice).
    stimulus  : the TSE protocol split by StimList TrialID, identical for all subjects: no test stimulus is seen
                by any subject in training (also removes any audio-content leak into the contrastive stage)."""
    tr, va, te = [], [], []
    if mode == "trial":
        g = np.random.default_rng(seed)
        for s in [s for s in C.SUBJECTS if s in recs]:
            ls = recs[s]["listens"]
            order = g.permutation(len(ls))
            n_tr, n_va = int(round(0.8 * len(ls))), int(round(0.1 * len(ls)))
            tr += [ls[i] for i in order[:n_tr]]
            va += [ls[i] for i in order[n_tr:n_tr + n_va]]
            te += [ls[i] for i in order[n_tr + n_va:]]
    elif mode == "stimulus":
        val_ids, test_ids = {3, 11, 19, 27, 35, 43, 51, 59}, {7, 15, 23, 31, 39, 47, 55, 61}
        for s in [s for s in C.SUBJECTS if s in recs]:
            for l in recs[s]["listens"]:
                (va if l["trial_id"] in val_ids else te if l["trial_id"] in test_ids else tr).append(l)
    else:
        raise ValueError(mode)
    return tr, va, te


def window_starts(length, window, stride):
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


# ============================================================================ windows
def attended_mel(l, start, cfg):
    """(80, Ta) log-mel of the attended and of the ignored stream for the EEG window [start, start+win).
    Mel frame k sits at EEG sample start + k * FS / MEL_RATE; the audio began `offset` EEG samples after the
    trial start; frames outside the audio are the floor value; which ear is attended comes from the gate."""
    ta = int(round(cfg.window_s * C.MEL_RATE))
    e = start + np.arange(ta) * (C.FS / C.MEL_RATE)
    f = np.round((e - l["offset"]) / C.FS * C.MEL_RATE).astype(int)
    left = l["gate"][np.clip(np.round(e).astype(int), 0, C.TRIAL_SAMPLES - 1)] > 0.5
    ok = (f >= 0) & (f < l["mel"].shape[2])
    fc = np.clip(f, 0, l["mel"].shape[2] - 1)
    ear_l, ear_r = np.asarray(l["mel"][l["stim"], 0, fc]), np.asarray(l["mel"][l["stim"], 1, fc])  # (Ta, 80)
    ear_l, ear_r = np.where(ok[:, None], ear_l, l["floor"]), np.where(ok[:, None], ear_r, l["floor"])
    att = np.where(left[:, None], ear_l, ear_r)
    ign = np.where(left[:, None], ear_r, ear_l)
    return att.T.astype(np.float32), ign.T.astype(np.float32)


class Windows(Dataset):
    """4 s EEG windows of the given listens. audio=True adds mel_att / mel_ign, neg=True also mel_neg (n_neg, 80, Ta):
    ATTENDED-STREAM NEGATIVES = windows of the same listen that do not overlap the positive and whose dominant
    attended ear equals the positive's (so neither trial identity nor the side can separate them from it)."""

    def __init__(self, listens, cfg, audio=False, neg=False):
        self.l, self.cfg, self.audio, self.neg = listens, cfg, audio, neg
        starts = window_starts(C.TRIAL_SAMPLES, cfg.win, cfg.stride)
        self.index = [(i, s) for i in range(len(listens)) for s in starts]
        self.cand = np.arange(0, C.TRIAL_SAMPLES - cfg.win + 1, C.FS // 4)     # negative candidate starts, 0.25 s grid

    def __len__(self):
        return len(self.index)

    def negatives(self, l, start):
        cs, w = l["cs"], self.cfg.win
        dom = (cs[self.cand + w] - cs[self.cand]) / w >= 0.5
        mine = (cs[start + w] - cs[start]) / w >= 0.5
        ok = np.abs(self.cand - start) >= int(self.cfg.neg_min_gap_s * C.FS)
        pool = self.cand[ok & (dom == mine)] if self.cfg.neg_same_ear else self.cand[ok]
        if len(pool) < self.cfg.n_neg:
            pool = self.cand[ok]
        picks = random.sample(list(pool), self.cfg.n_neg)
        return np.stack([attended_mel(l, int(p), self.cfg)[0] for p in picks])

    def __getitem__(self, i):
        li, s = self.index[i]
        l, w = self.l[li], self.cfg.win
        out = dict(eeg=torch.from_numpy(np.array(l["subject_eeg"][l["trial"], :, s:s + w])),
                   gate=torch.from_numpy(l["gate"][s:s + w][None].copy()))
        if self.audio:
            att, ign = attended_mel(l, s, self.cfg)
            out.update(mel_att=torch.from_numpy(att), mel_ign=torch.from_numpy(ign))
            if self.neg:
                out["mel_neg"] = torch.from_numpy(self.negatives(l, s).astype(np.float32))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    build_cache(ap.parse_args().force)
