"""
Low-level helpers: .mat parsing, StimList parsing, switch-segment labels,
EEG band-pass bank, and window/stream construction.
"""

import os
import re

import numpy as np
import scipy.io as sio
from scipy import signal

from saasd_config import (BANDS, FS, LABEL_MAP, LEFT_CODE, RIGHT_CODE, MAX_START_OFFSET)


def code_of(x):
    """Normalise an event type code ('11', 11, 11.0, ' 11') -> '11'."""
    s = str(x).strip()
    try:
        return str(int(float(s)))
    except ValueError:
        return s


# ------------------------------------------------------------------ .mat
def load_subject_mat(mat_path):
    d = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    eeg = d["EEG_new"]
    data = np.asarray(eeg.data, dtype=np.float32)          # (C, T, trials)
    events = np.atleast_2d(np.asarray(eeg.event, dtype=object))
    return data, events


def group_events_by_trial(events):
    """-> {trial_idx: [(code, latency), ...] sorted by latency}"""
    g = {}
    for r in events:
        try:
            t = int(r[4])
            lat = float(r[1])
        except (TypeError, ValueError):
            continue
        g.setdefault(t, []).append((code_of(r[0]), lat))
    for t in g:
        g[t].sort(key=lambda x: x[1])
    return g


def trial_info(grouped, trial_idx, trial_len, stim_codes):
    """
    Returns (stim_code | None, audio_offset_samples, segments).
    segments = [(start, end, label)] in trial-local 0-indexed samples, label 0=L, 1=R.
    """
    rows = grouped.get(trial_idx, [])
    trial_start = (trial_idx - 1) * trial_len + 1

    code, offset = None, 0
    for c, lat in rows:
        if c in stim_codes:
            code = c
            rel = int(round(lat - trial_start))
            offset = rel if 0 <= rel <= MAX_START_OFFSET else 0
            break

    switches = []
    for c, lat in rows:
        if c in (LEFT_CODE, RIGHT_CODE):
            rel = int(round(lat - trial_start))
            rel = max(0, min(rel, trial_len))
            switches.append((rel, LABEL_MAP[c]))
    switches.sort(key=lambda x: x[0])

    segments = []
    for i, (start, label) in enumerate(switches):
        end = switches[i + 1][0] if i + 1 < len(switches) else trial_len
        if end > start:
            segments.append((start, end, label))
    return code, offset, segments


# ------------------------------------------------------------------ StimList
def load_stim_list(path):
    """-> {trigger_code: {"mix_file":..., "ear":..., "trial_id":...}}"""
    import openpyxl
    ws = openpyxl.load_workbook(path, data_only=True).active
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() if h is not None else "" for h in rows[0]]
    idx = {h: i for i, h in enumerate(header)}
    out = {}
    for r in rows[1:]:
        if r[0] is None or r[idx["Trigger"]] is None:
            continue
        out[code_of(r[idx["Trigger"]])] = {
            "mix_file": str(r[idx["MixFile"]]).strip(),
            "ear": str(r[idx["EarCondition"]]).strip(),
            "trial_id": int(r[idx["TrialID"]]),
        }
    return out


def resolve_audio_path(audio_root, mix_file):
    """StimList says mix_001.wav, the folder has mixed_001.wav -> try both spellings."""
    m = re.search(r"(\d+)", mix_file)
    cands = []
    if m:
        n = int(m.group(1))
        cands += [f"mixed_{n:03d}.wav", f"mix_{n:03d}.wav", f"mixed_{n}.wav", f"mix_{n}.wav"]
    cands.append(mix_file)
    for c in cands:
        p = os.path.join(audio_root, c)
        if os.path.exists(p):
            return p
    return None


# ------------------------------------------------------------------ EEG bands
_SOS = [signal.butter(4, [lo, hi], btype="band", fs=FS, output="sos") for lo, hi in BANDS]


def bandpass_bank(trial):
    """trial: (C, T) -> (N_bands, C, T) float32, each band z-scored per channel."""
    out = np.empty((len(_SOS), trial.shape[0], trial.shape[1]), dtype=np.float32)
    for i, sos in enumerate(_SOS):
        y = signal.sosfiltfilt(sos, trial.astype(np.float64), axis=1)
        y = (y - y.mean(axis=1, keepdims=True)) / (y.std(axis=1, keepdims=True) + 1e-8)
        out[i] = y
    return out


# ------------------------------------------------------------------ windows
def stream_windows(segments, n_samples, win, stride):
    """
    Chronological window stream of one trial, starting at the first attention event.
    Window label = mode of the sample-wise labels inside the window.
    Returns (starts, labels, purity): purity = fraction of labelled samples in the window that carry the
    window label (1.0 = no switch inside the window).
    """
    if not segments:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    lab = -np.ones(n_samples, dtype=np.int8)
    for s, e, l in segments:
        lab[s:e] = l
    pos = segments[0][0]
    starts, labels, purity = [], [], []
    while pos + win <= n_samples:
        seg = lab[pos:pos + win]
        seg = seg[seg >= 0]
        if len(seg):
            cnt = np.bincount(seg, minlength=2)
            labels.append(int(cnt.argmax()))
            purity.append(cnt.max() / cnt.sum())
            starts.append(pos)
        pos += stride
    return np.asarray(starts, dtype=int), np.asarray(labels, dtype=int), np.asarray(purity, dtype=np.float32)
