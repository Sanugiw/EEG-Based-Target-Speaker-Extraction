"""AASD for the SAGE reference: EEG trials, their stimuli (8 kHz stereo; channel 0 = left ear), the 179/184
attention labels and the paper's split (per subject, its 60 trials 8:1:1 at random, seed 42 as in sage.ipynb).

    python data.py      # load everything, print the split and how many test stimuli were also heard in training

Labels: each marker names the attended ear until the next one. The lead-in before the first marker is unlabelled
(valid = 0) and excluded from every loss and metric. Nothing is cached: the .mat files load in about a minute.
"""
import json
from math import gcd

import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import config as C

WIN = int(C.WIN_S * C.EEG_FS)                       # 512 EEG samples
HOP = int(C.HOP_S * C.EEG_FS)
A_PER_E = C.SR / C.EEG_FS                           # 62.5 audio samples per EEG sample
A_WIN = int(C.WIN_S * C.SR)                         # 32000


# ================================================================ audio
def load_stimlist():
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    return {int(r["Trigger"]): str(r["MixFile"]).strip() for _, r in df.iterrows()}


def load_audio(mix_file):
    """mix_NNN.wav (StimList name) -> (2, 60 s * SR) float32, row 0 = left ear, row 1 = right ear."""
    path = C.AUDIO_DIR / mix_file.replace("mix_", "mixed_")
    if not path.suffix:
        path = path.with_suffix(".wav")
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    assert x.shape[1] == 2, f"{path.name}: expected stereo"
    g = gcd(int(fs), C.SR)
    x = resample_poly(x, C.SR // g, int(fs) // g, axis=0).astype(np.float32).T
    n = int(C.TRIAL_SAMPLES * A_PER_E)
    if x.shape[1] < n:
        x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    x = np.ascontiguousarray(x[:, :n])
    if C.NORMALIZE_RMS:
        power = np.mean(x ** 2, axis=1, dtype=np.float64)
        if np.all(power > 0):
            # Give each talker half of the original total stem power.
            gains = np.sqrt(power.mean() / power).astype(x.dtype)
            x *= gains[:, None]
    return x


# ================================================================ EEG + labels
def load_subject(subj):
    """-> eeg (trials, 62, 7680) float16 (per-trial, per-channel z-score), events: per trial [(code, sample)]."""
    m = sio.loadmat(str(C.EEG_DIR / subj / f"{subj}.mat"), squeeze_me=True, struct_as_record=False)["EEG_new"]
    data = np.asarray(m.data, np.float32)
    assert data.shape[:2] == (C.N_EEG_CH, C.TRIAL_SAMPLES), f"{subj}: EEG layout {data.shape}"
    data = data.transpose(2, 0, 1)
    data = (data - data.mean(-1, keepdims=True)) / (data.std(-1, keepdims=True) + 1e-6)
    events = [[] for _ in range(data.shape[0])]
    for typ, lat, _, _, epoch in np.atleast_2d(m.event):
        k = int(epoch) - 1
        events[k].append((int(float(typ)), int(round(float(lat))) - 1 - k * C.TRIAL_SAMPLES))
    return data.astype(np.float16), [sorted(e, key=lambda x: x[1]) for e in events]


def trial_labels(events):
    """-> gate (T,) 1 = left, valid (T,), switch target (T,), switch samples [side changes after the first marker]."""
    T = C.TRIAL_SAMPLES
    gate, valid, sw = np.zeros(T, np.float32), np.zeros(T, np.float32), np.zeros(T, np.float32)
    marks, deb = [], int(C.DEBOUNCE_S * C.EEG_FS)
    for code, s in events:
        if code in C.LABEL_CODES and 0 <= s < T:
            if marks and marks[-1][1] == C.LABEL_CODES[code] and s - marks[-1][0] <= deb:
                continue
            marks.append((s, C.LABEL_CODES[code]))
    switches = []
    for i, (s, state) in enumerate(marks):
        gate[s:] = state
        if i > 0 and state != marks[i - 1][1]:
            switches.append(s)
    if marks:
        valid[marks[0][0]:] = 1
    h = int(C.SWITCH_HALF_S * C.EEG_FS)
    for s in switches:
        sw[max(s - h, 0):s + h + 1] = 1
    return gate, valid, sw, switches


def split_by_stimulus(stim):
    """switch_tse's split: by StimList TrialID (val 3, 11, ...; test 7, 15, ...; train = the rest), every subject."""
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    tid = {str(r["MixFile"]).strip(): int(r["TrialID"]) for _, r in df.iterrows()}
    out = {"train": [], "val": [], "test": []}
    for si, files in enumerate(stim):
        for t, f in enumerate(files):
            k = "val" if tid[f] in C.VAL_TRIAL_IDS else "test" if tid[f] in C.TEST_TRIAL_IDS else "train"
            out[k].append((si, t))
    return out


def split_trials(n_subjects, n_trials=60):
    """Paper split: per subject a random permutation of its trials, 48 / 6 / 6 (same RNG use as sage.ipynb)."""
    rng = np.random.default_rng(C.SEED)
    out = {"train": [], "val": [], "test": []}
    for si in range(n_subjects):
        order = rng.permutation(n_trials)
        a, b = int(round(C.SPLIT[0] * n_trials)), int(round(C.SPLIT[1] * n_trials))
        out["train"] += [(si, int(t)) for t in order[:a]]
        out["val"] += [(si, int(t)) for t in order[a:a + b]]
        out["test"] += [(si, int(t)) for t in order[a + b:]]
    return out


def load_all(subjects=None, verbose=True):
    """-> dict(subjects, eeg [per subject (60, 62, 7680) f16], labels [per subject: list of trial_labels],
    stim [per subject: mix file per trial], audio {mix file: (2, N)}, split)."""
    subjects = subjects or C.SUBJECTS
    stimlist = load_stimlist()
    eeg, labels, stim = [], [], []
    for subj in subjects:
        d, ev = load_subject(subj)
        eeg.append(d)
        labels.append([trial_labels(e) for e in ev])
        files = []
        for e in ev:
            trig = [c for c, _ in e if c in stimlist and 11 <= c <= 70]
            assert len(trig) == 1, f"{subj}: stimulus triggers {trig}"
            files.append(stimlist[trig[0]])
        stim.append(files)
        if verbose:
            print(f"  loaded {subj}: {d.shape}", flush=True)
    audio = {f: load_audio(f) for f in sorted({f for s in stim for f in s})}
    return dict(subjects=subjects, eeg=eeg, labels=labels, stim=stim, audio=audio,
                split=split_by_stimulus(stim) if C.STIM_SPLIT else split_trials(len(subjects), eeg[0].shape[0]))


# ================================================================ datasets
class StimCrops(Dataset):
    """Stage 1: (mixture, [left, right]) 4 s crops of the stimuli heard in the given trials.
    train: n_items random crops; else a fixed 4 s grid over each stimulus."""

    def __init__(self, D, refs, n_items=None):
        self.audio = D["audio"]
        self.files = sorted({D["stim"][si][t] for si, t in refs})
        n = next(iter(self.audio.values())).shape[1]
        self.n_items = n_items
        self.grid = [(f, a) for f in self.files for a in range(0, n - A_WIN + 1, A_WIN)]

    def __len__(self):
        return self.n_items or len(self.grid)

    def __getitem__(self, i):
        if self.n_items:
            f = self.files[np.random.randint(len(self.files))]
            a = np.random.randint(self.audio[f].shape[1] - A_WIN + 1)
        else:
            f, a = self.grid[i]
        s = torch.from_numpy(self.audio[f][:, a:a + A_WIN].copy())
        return s.sum(0), s


class TrialWindows(Dataset):
    """Stages 2-3: 4 s windows (hop 2 s) of the given trials with >= MIN_VALID labelled.
    -> eeg (62, 512), mix (32000), src (2, 32000) [left, right], gate / valid / switch (512,).
    train: each start jittered by up to +-1 s (even EEG samples, so the audio offset stays an integer)."""

    def __init__(self, D, refs, train):
        self.D, self.train = D, train
        self.index = []
        for si, t in refs:
            valid = D["labels"][si][t][1]
            for s in range(0, C.TRIAL_SAMPLES - WIN + 1, HOP):
                if valid[s:s + WIN].mean() >= C.MIN_VALID:
                    self.index.append((si, t, s))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, t, s = self.index[i]
        if self.train:
            s = int(np.clip(s + 2 * np.random.randint(-HOP // 4, HOP // 4 + 1), 0, C.TRIAL_SAMPLES - WIN))
        gate, valid, sw, _ = self.D["labels"][si][t]
        a = int(s * A_PER_E)
        src = torch.from_numpy(self.D["audio"][self.D["stim"][si][t]][:, a:a + A_WIN].copy())
        return dict(eeg=torch.from_numpy(self.D["eeg"][si][t, :, s:s + WIN].astype(np.float32)),
                    mix=src.sum(0), src=src,
                    gate=torch.from_numpy(gate[s:s + WIN].copy()), valid=torch.from_numpy(valid[s:s + WIN].copy()),
                    switch=torch.from_numpy(sw[s:s + WIN].copy()))


if __name__ == "__main__":
    D = load_all()
    sp = D["split"]
    print(f"trials train / val / test: {len(sp['train'])} / {len(sp['val'])} / {len(sp['test'])}")
    files = {k: {D["stim"][si][t] for si, t in v} for k, v in sp.items()}
    seen = sum(D["stim"][si][t] in files["train"] for si, t in sp["test"])
    print(f"stimuli: train {len(files['train'])}, val {len(files['val'])}, test {len(files['test'])}; "
          f"test trials whose stimulus is also in training: {seen} / {len(sp['test'])}")
    n_sw = sum(len(lab[3]) for L in D["labels"] for lab in L)
    print(f"side changes after the first marker: {n_sw} ({n_sw / sum(len(L) for L in D['labels']):.2f} per trial)")
    print(f"windows: train {len(TrialWindows(D, sp['train'], True))}, val {len(TrialWindows(D, sp['val'], False))}")
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta = {k: [[D["subjects"][si], t + 1, D["stim"][si][t]] for si, t in v] for k, v in sp.items()}
    (C.CACHE_DIR / "split.json").write_text(json.dumps(meta, indent=1))
    print(f"split written to {C.CACHE_DIR / 'split.json'}")
