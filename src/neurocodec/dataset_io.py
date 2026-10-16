"""Reading the AASD dataset: EEG .mat files, the StimList mapping and the 179/184 attention timeline.

Layout of dataset/eeg/S<n>/S<n>.mat (verified on all 18 subjects):

    EEG_new.data   (62 channels, 7680 samples, 60 trials) float32, 128 Hz, 60 s per trial
    EEG_new.event  (n_events, 5) rows of [type, latency, urevent, duration, epoch]
                   type     '11'..'70'  stimulus trigger (StimList 'Trigger'), at trial onset
                            '179'       attention switches to the LEFT ear
                            '184'       attention switches to the RIGHT ear
                   latency  1-based sample index into the trials concatenated end to end
                   epoch    1-based trial index

The channel axis is 62 and the trial axis is 60. The two are easy to swap (StimList has 62 rows),
and a swapped array still looks like valid EEG while being unrelated to the audio, so the layout is
asserted here instead of inferred.

StimList rows 1-2 (triggers 71/72, mix_100/mix_200) were never presented. S8-S11 heard 30 stimuli
twice instead of 60 once; the trigger still identifies the stimulus, so they are mapped the same way.
"""
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

import config as C


# ================================================================ EEG .mat
def load_subject(subj):
    """-> (data (trials, ch, T) float32, events: list per trial of (code, t_sec) sorted by time)."""
    eeg = sio.loadmat(str(C.EEG_DIR / subj / f"{subj}.mat"), squeeze_me=True,
                      struct_as_record=False)["EEG_new"]
    data = np.asarray(eeg.data, np.float32)
    n_ch, pnts, n_trials = data.shape
    if n_ch != C.N_EEG_CHANNELS or pnts != C.TRIAL_SAMPLES:
        raise ValueError(f"{subj}: EEG_new.data is {data.shape}, expected "
                         f"({C.N_EEG_CHANNELS}, {C.TRIAL_SAMPLES}, n_trials)")

    events = [[] for _ in range(n_trials)]
    for typ, lat, _, _, epoch in eeg.event:
        k = int(epoch) - 1
        t = (float(lat) - 1 - k * pnts) / C.EEG_FS
        if not 0 <= t < pnts / C.EEG_FS:
            raise ValueError(f"{subj}: event {typ} at latency {lat} lies outside trial {k + 1}")
        events[k].append((int(typ), t))
    return np.ascontiguousarray(data.transpose(2, 0, 1)), [sorted(e, key=lambda x: x[1]) for e in events]


# ================================================================ StimList / audio
def load_stimlist():
    """StimList rows keyed by trigger code. Column names carry stray tabs ('Trigger\\t')."""
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    return {int(r["Trigger"]): r for _, r in df.iterrows()}


def stim_row(events, stim):
    """The StimList row of a trial, from the stimulus trigger at its onset."""
    codes = [c for c, _ in events if c in stim]
    if len(codes) != 1:
        raise ValueError(f"expected one stimulus trigger per trial, found {codes}")
    return stim[codes[0]]


def audio_path(row):
    """StimList says mix_001.wav; the folder holds mixed_001.wav."""
    p = C.AUDIO_DIR / str(row["MixFile"]).replace("mix_", "mixed_")
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def load_stereo(path):
    """(2, N) float32 at CODEC_SR: row 0 = left ear, row 1 = right ear."""
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if x.shape[1] != 2:
        raise ValueError(f"{path.name}: expected a dichotic stereo file, got {x.shape[1]} channel(s)")
    if fs != C.CODEC_SR:
        g = gcd(int(fs), C.CODEC_SR)
        x = resample_poly(x, C.CODEC_SR // g, int(fs) // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(x.T)


def ear_genders(row):
    """('male', 'female') or ('female', 'male') for (left, right), from EarCondition."""
    left_male = str(row["EarCondition"]).strip().lower().startswith("left male")
    return ("male", "female") if left_male else ("female", "male")


# ================================================================ labels
def speaker_timeline(events, n):
    """events [(code, t)] -> (n,) int8 attended ear at EEG_FS: 0 left, 1 right, -1 unknown.

    Each 179/184 names the ear attended from that moment until the next marker. The first marker
    usually comes 1-2 s into the trial; if it is within LEADIN_FILL_S it is taken to hold from t=0.
    """
    vec = np.full(n, -1, np.int8)
    marks = [(t, C.LABEL_CODES[c]) for c, t in events if c in C.LABEL_CODES]
    for t, spk in marks:
        vec[int(round(t * C.EEG_FS)):] = spk
    if marks and marks[0][0] < C.LEADIN_FILL_S:
        vec[:int(round(marks[0][0] * C.EEG_FS))] = marks[0][1]
    return vec


def nearest_resample(v, n):
    """Nearest-neighbour resample of an integer timeline to n samples."""
    return v[np.minimum((np.arange(n) * len(v) / n).astype(int), len(v) - 1)]


def _ramp_transitions(a, w):
    """Replace each step in a piecewise-constant signal by a raised-cosine ramp of half-width w."""
    for k in np.flatnonzero(a[1:] != a[:-1]):
        lo, hi = max(int(k) - w + 1, 0), min(int(k) + w + 1, len(a))
        if hi - lo >= 2:
            t = np.linspace(0.0, 1.0, hi - lo, dtype=np.float32)
            a[lo:hi] = a[lo] + (a[hi - 1] - a[lo]) * 0.5 * (1.0 - np.cos(np.pi * t))
    return a


def attention_gains(spk, n, sr):
    """Timeline -> per-sample gains (g_left, g_right) at sr, cross-faded over SWITCH_XFADE_S.

    A hard 0/1 switch in the target waveform is a step discontinuity no model can reproduce; the
    short cross-fade keeps the switch time but makes the target reachable. Unknown samples get 0.
    """
    s = nearest_resample(spk, n)
    g1 = (s == 1).astype(np.float32)
    known = (s >= 0).astype(np.float32)
    w = max(int(round(C.SWITCH_XFADE_S * sr)), 1)
    if w > 1:
        _ramp_transitions(g1, w)
        _ramp_transitions(known, w)
    g1 = np.clip(g1, 0, 1) * known
    return np.clip(1 - g1, 0, 1) * known, g1


# ================================================================ EEG preprocessing
def preprocess_eeg(eeg):
    """(ch, T) raw trial at EEG_FS -> common-average reference, band-pass, per-channel z-score."""
    eeg = eeg.astype(np.float64)
    eeg = eeg - eeg.mean(0, keepdims=True)
    eeg = sosfiltfilt(butter(4, C.BANDPASS, btype="band", fs=C.EEG_FS, output="sos"), eeg, axis=1)
    eeg = (eeg - eeg.mean(1, keepdims=True)) / (eeg.std(1, keepdims=True) + 1e-8)
    return eeg.astype(np.float32)


def window_starts(n_eeg):
    """Start samples of the EEG_WIN windows at HOP_S hop over a trial of n_eeg samples."""
    return list(range(0, max(n_eeg - C.EEG_WIN, 0) + 1, int(C.HOP_S * C.EEG_FS)))
