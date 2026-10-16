"""Signal preprocessing, per-subject alignment and window loading for LateralGAT.

The recordings stay at 128 Hz. Each trial is band-passed 1-45 Hz (the data
are already low-passed at ~45 Hz; the 1 Hz high-pass removes the slow drifts
that dominate the raw power), then aligned per subject with a matrix computed
from all of that subject's trials, without labels:

* ``ea``: Euclidean alignment (He & Wu, IEEE TBME 2020), x -> R^(-1/2) x with
  R the subject's mean trial covariance, so every subject's mean covariance
  becomes the identity. R is shrunk towards a scaled identity first: the
  raw covariance is badly conditioned (~4e5 for S1) and its inverse square
  root would blow up near-silent spatial components;
* ``zscore``: per-channel z-score over the subject's recording.

The held-out subject is aligned the same way. This needs only that subject's
unlabelled EEG, as a calibration recording would provide.

Windows are built as in the REVE and CBraMod scripts (``subject_windows``,
stride equal to the window length, no transition buffer).
"""

import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from transfomer_model.data_utils import load_subject_mat, subject_windows


SOURCE_HZ = 128
BAND_HZ = (1.0, 45.0)
N_CHANNELS = 62
ALIGNMENTS = ("ea", "zscore")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def filter_signal(signal):
    """Band-pass a ``(channels, time)`` 128 Hz signal."""
    sos = butter(4, BAND_HZ, btype="bandpass", fs=SOURCE_HZ, output="sos")
    return sosfiltfilt(sos, signal, axis=1).astype(np.float32)


def alignment_matrix(signals, alignment, shrinkage):
    """``(channels, channels)`` matrix that aligns a subject's filtered trials."""
    if alignment == "zscore":
        std = np.concatenate(signals, axis=1).std(axis=1, dtype=np.float64)
        return np.diag(1 / (std + 1e-6))
    if alignment != "ea":
        raise ValueError(f"unknown alignment: {alignment}")
    covariance = np.mean([s.astype(np.float64) @ s.T / s.shape[1] for s in signals], axis=0)
    n = len(covariance)
    covariance = (1 - shrinkage) * covariance + shrinkage * np.trace(covariance) / n * np.eye(n)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T


def load_subject(data_root, subject, window_seconds, alignment, shrinkage):
    """One subject's aligned windows ``(windows, 62, samples)`` float16, labels and trial numbers."""
    window_samples = round(window_seconds * SOURCE_HZ)
    data, events = load_subject_mat(str(Path(data_root) / subject / f"{subject}.mat"))
    if data.shape[0] != N_CHANNELS:
        raise ValueError(f"{subject} has {data.shape[0]} channels; expected {N_CHANNELS}")
    records = subject_windows(
        data, events, n_trials=data.shape[2], trial_len=data.shape[1],
        window_samples=window_samples, stride=window_samples,
    )
    signals = [filter_signal(data[:, :, trial]) for trial in range(data.shape[2])]
    del data
    matrix = alignment_matrix(signals, alignment, shrinkage).astype(np.float32)

    windows = np.empty((len(records), N_CHANNELS, window_samples), dtype=np.float16)
    for index, record in enumerate(records):
        start = record["start"]
        windows[index] = matrix @ signals[record["trial"] - 1][:, start:start + window_samples]
    labels = np.array([record["label"] for record in records], dtype=np.int64)
    trials = np.array([record["trial"] for record in records])
    return windows, labels, trials


def load_dataset(data_root, subjects, window_seconds, alignment, shrinkage, device):
    """All windows of all subjects as one float16 tensor (kept on ``device``)."""
    eeg, labels, subject_ids, trials = [], [], [], []
    for subject in subjects:
        windows, y, subject_trials = load_subject(data_root, subject, window_seconds, alignment, shrinkage)
        eeg.append(torch.from_numpy(windows))
        labels.append(y)
        subject_ids += [subject] * len(y)
        trials.append(subject_trials)
        log(f"  {subject}: {len(y)} windows (Right={int(y.sum())})")
    return (
        torch.cat(eeg).to(device),
        np.concatenate(labels),
        np.array(subject_ids),
        np.concatenate(trials),
    )
