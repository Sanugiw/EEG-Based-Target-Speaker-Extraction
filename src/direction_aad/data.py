"""Fixed-grid, EEG-only windows on the existing AASD stimulus split."""

import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat

from src.Encoder_NODE.config import CACHE_DIR, CHANNELS, EEG_DIR, EEG_FS, MIRROR_PERM, TRIAL_SAMPLES


WINDOW = 2 * EEG_FS
KEYPRESS_MARGIN = 2 * EEG_FS
LEFT = [i for i, partner in enumerate(MIRROR_PERM) if i < partner]
RIGHT = [MIRROR_PERM[i] for i in LEFT]


@dataclass
class Windows:
    eeg: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    mixtures: np.ndarray
    far_from_press: np.ndarray


def windows_for_listen(listen):
    """Only score complete windows with one known direction on a trial-time grid."""
    presses = np.array([start for start, _, _ in listen["segments"]])
    for start, end, side in listen["segments"]:
        grid_start = ((start + WINDOW - 1) // WINDOW) * WINDOW
        for offset in range(grid_start, end - WINDOW + 1, WINDOW):
            near_press = np.any((presses >= offset - KEYPRESS_MARGIN) &
                                (presses <= offset + WINDOW + KEYPRESS_MARGIN))
            yield offset, side, not near_press


def load_eeg_mat(subject):
    mat = loadmat(EEG_DIR / subject / f"{subject}.mat", squeeze_me=True, struct_as_record=False)
    eeg = mat["EEG_new"].data
    if eeg.shape[:2] != (len(CHANNELS), TRIAL_SAMPLES):
        raise ValueError(f"Unexpected EEG dimensions for {subject}: {eeg.shape}")
    return eeg


def load_raw_windows(max_windows=None, seed=42):
    listens = json.loads((CACHE_DIR / "listens.json").read_text())
    mixture_splits = defaultdict(set)
    indices = {split: [] for split in ("train", "val", "test")}
    for listen in listens:
        mix = listen["mix_file"]
        mixture_splits[mix].add(listen["split"])
        for offset, side, far in windows_for_listen(listen):
            indices[listen["split"]].append((listen["subject"], mix, listen["trial"], offset, side, far))
    if any(len(splits) > 1 for splits in mixture_splits.values()):
        raise ValueError("An audio mixture occurs in multiple splits")

    rng = np.random.default_rng(seed)
    by_subject = defaultdict(list)
    result = {}
    for split, rows in indices.items():
        if max_windows is not None and len(rows) > max_windows:
            rows = [rows[i] for i in sorted(rng.choice(len(rows), max_windows, replace=False))]
        subjects, mixtures, trials, offsets, labels, far = zip(*rows)
        result[split] = Windows(np.empty((len(rows), len(CHANNELS), WINDOW), dtype=np.float16),
                                np.array(labels), np.array(subjects), np.array(mixtures), np.array(far))
        for idx, (subject, trial, offset) in enumerate(zip(subjects, trials, offsets)):
            by_subject[subject].append((split, idx, trial, offset))

    # Read the released EEG directly. The NODE cache mixes channels and normalizes whole trials.
    for subject, rows in by_subject.items():
        eeg = load_eeg_mat(subject)
        for split, idx, trial, offset in rows:
            window = eeg[:, offset:offset + WINDOW, trial].astype(np.float32)
            window -= window.mean(axis=-1, keepdims=True)
            result[split].eeg[idx] = window
        del eeg

    return result, {split: sorted(mix for mix, memberships in mixture_splits.items() if split in memberships)
                    for split in result}


def scale_windows(windows, participant=False):
    """Fit robust channel scales using training windows. Mirror partners share a scale."""
    train = windows["train"]
    rms = np.concatenate([np.sqrt(np.mean(chunk.astype(np.float32) ** 2, axis=-1))
                          for chunk in np.array_split(train.eeg, max(1, (len(train.eeg) + 511) // 512))])

    def tied_scale(rows):
        scale = np.median(rows, axis=0)
        return np.maximum((scale + scale[MIRROR_PERM]) / 2, 1e-6)

    global_scale = tied_scale(rms)
    subject_scales = {subject: tied_scale(rms[train.subjects == subject])
                      for subject in np.unique(train.subjects)} if participant else {}
    scaled = {}
    for split, data in windows.items():
        scale = np.stack([subject_scales.get(subject, global_scale) for subject in data.subjects])
        eeg = np.empty_like(data.eeg)
        for start in range(0, len(eeg), 512):
            chunk = slice(start, start + 512)
            eeg[chunk] = (data.eeg[chunk].astype(np.float32) / scale[chunk, :, None]).clip(-8, 8)
        scaled[split] = eeg
    return scaled, global_scale, subject_scales


def load_windows(max_windows=None, seed=42):
    windows, mixtures = load_raw_windows(max_windows, seed)
    scaled, _, _ = scale_windows(windows)
    for split, data in windows.items():
        data.eeg = scaled[split]
    return windows, mixtures
