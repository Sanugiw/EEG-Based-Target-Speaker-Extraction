"""Signal preprocessing and window loading for the AASD CBraMod scripts.

Follows CBraMod's pretraining pipeline (paper Sec. 4.1): band-pass
0.3-75 Hz, resample to 200 Hz, and express the signal in units of 100 uV so
values lie mostly in [-1, 1]. The AASD recordings are 128 Hz, already
low-passed at ~45 Hz and free of line noise, so the 60 Hz notch is skipped and
the 75 Hz cut-off has no effect in practice.

Windows are built exactly as in the REVE scripts (``subject_windows`` with
stride equal to the window length and no transition buffer), so both encoders
are evaluated on the same windows.
"""

import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

from cbramod.cbramod_model import PATCH_SAMPLES
from transfomer_model.data_utils import load_subject_mat, subject_windows


SOURCE_HZ = 128
TARGET_HZ = 200
N_CHANNELS = 62
BAND_HZ = (0.3, 75.0)
UNIT_UV = 100.0
# Pretraining discarded samples above 100 uV (1 unit). AASD has 0.2-1.6% of
# such samples; they are kept, but clipped at +-500 uV to bound large artifacts.
CLIP_UNITS = 5.0
CLIP_STD = 15.0
# "uv100" is CBraMod's scaling; "subject" is the REVE scripts' per-channel
# z-score over the whole subject recording, kept as an ablation.
SCALING_MODES = ("uv100", "subject")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def validate_window_seconds(window_seconds):
    """Return the window length as whole seconds, i.e. the number of 1 s CBraMod patches."""
    if not np.isfinite(window_seconds) or window_seconds < 1 or abs(window_seconds - round(window_seconds)) > 1e-9:
        raise ValueError("window_seconds must be a whole number of seconds; CBraMod patches are 1 s")
    return round(window_seconds)


def preprocess_signal(signal):
    """Resample a ``(channels, time)`` 128 Hz signal to 200 Hz and band-pass it."""
    signal = resample_poly(np.asarray(signal), TARGET_HZ, SOURCE_HZ, axis=1)
    sos = butter(4, BAND_HZ, btype="bandpass", fs=TARGET_HZ, output="sos")
    return sosfiltfilt(sos, signal, axis=1).astype(np.float32, copy=False)


def scale_trials(signals, scaling):
    """Scale filtered trials ``{trial: (channels, time)}`` as ``scaling`` says."""
    if scaling == "uv100":
        return {trial: np.clip(s / UNIT_UV, -CLIP_UNITS, CLIP_UNITS) for trial, s in signals.items()}
    if scaling != "subject":
        raise ValueError(f"unknown scaling mode: {scaling}")
    count = sum(s.shape[1] for s in signals.values())
    mean = sum(s.sum(axis=1, keepdims=True, dtype=np.float64) for s in signals.values()) / count
    squares = sum(np.square(s, dtype=np.float64).sum(axis=1, keepdims=True) for s in signals.values())
    std = np.sqrt(np.maximum(squares / count - mean**2, 0.0))
    return {
        trial: np.clip((s - mean) / (std + 1e-6), -CLIP_STD, CLIP_STD).astype(np.float32)
        for trial, s in signals.items()
    }


def load_subject(data_root, subject, window_seconds, scaling):
    """One subject's windows as ``(windows, channels, seconds, 200)`` float16.

    Returns the windows, labels, trial numbers, and the fraction of filtered
    samples above 100 uV (what CBraMod's pretraining data excluded).
    """
    seconds = validate_window_seconds(window_seconds)
    window_samples = seconds * SOURCE_HZ
    data, events = load_subject_mat(str(Path(data_root) / subject / f"{subject}.mat"))
    if data.shape[0] != N_CHANNELS:
        raise ValueError(f"{subject} has {data.shape[0]} channels; expected {N_CHANNELS}")
    records = subject_windows(
        data, events, n_trials=data.shape[2], trial_len=data.shape[1],
        window_samples=window_samples, stride=window_samples,
    )
    signals = {trial: preprocess_signal(data[:, :, trial - 1]) for trial in range(1, data.shape[2] + 1)}
    del data
    above_100uv = float(np.mean([np.mean(np.abs(s) > UNIT_UV) for s in signals.values()]))
    signals = scale_trials(signals, scaling)

    windows = np.empty((len(records), N_CHANNELS, seconds, PATCH_SAMPLES), dtype=np.float16)
    for index, record in enumerate(records):
        start = round(record["start"] * TARGET_HZ / SOURCE_HZ)
        window = signals[record["trial"]][:, start:start + seconds * TARGET_HZ]
        windows[index] = window.reshape(N_CHANNELS, seconds, PATCH_SAMPLES)
    labels = np.array([record["label"] for record in records], dtype=np.int64)
    trials = np.array([record["trial"] for record in records])
    return windows, labels, trials, above_100uv


def load_dataset(data_root, subjects, window_seconds, scaling, device):
    """All windows of all subjects as one float16 tensor (kept on ``device``)."""
    eeg, labels, subject_ids, trials = [], [], [], []
    for subject in subjects:
        windows, y, subject_trials, above_100uv = load_subject(data_root, subject, window_seconds, scaling)
        eeg.append(torch.from_numpy(windows))
        labels.append(y)
        subject_ids += [subject] * len(y)
        trials.append(subject_trials)
        log(f"  {subject}: {len(y)} windows (Right={int(y.sum())}) | samples >100 uV: {above_100uv:.2%}")
    return (
        torch.cat(eeg).to(device),
        np.concatenate(labels),
        np.array(subject_ids),
        np.concatenate(trials),
    )
