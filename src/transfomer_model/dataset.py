"""
PyTorch Dataset for the AASD attention-switch-detection task.

Split strategy: trial-level, per subject, then pooled.
For every subject independently, its 60 trials are shuffled and split
80/10/10 into train/val/test trial IDs. Windows are only ever built from
trials assigned to a given split, so no window from a given trial can
leak across splits. The resulting window lists are then pooled across
all 18 subjects.
"""

import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from transfomer_model.config import DATA_ROOT, SUBJECTS, TRAIN_FRAC, VAL_FRAC, SPLIT_SEED
from transfomer_model.data_utils import load_subject_mat, subject_windows


def _split_trials(n_trials, seed):
    idx = list(range(1, n_trials + 1))
    rng = random.Random(seed)
    rng.shuffle(idx)
    n_train = int(round(n_trials * TRAIN_FRAC))
    n_val = int(round(n_trials * VAL_FRAC))
    train = set(idx[:n_train])
    val = set(idx[n_train:n_train + n_val])
    test = set(idx[n_train + n_val:])
    return train, val, test


def load_all_subjects(data_root=DATA_ROOT, subjects=SUBJECTS):
    """Load every subject's .mat file. Returns dict: subj -> (data, events)."""
    subj_data = {}
    for s in subjects:
        mat_path = os.path.join(data_root, s, f"{s}.mat")
        if not os.path.exists(mat_path):
            print(f"[warn] {mat_path} not found, skipping {s}")
            continue
        data, events = load_subject_mat(mat_path)
        subj_data[s] = (data, events)
    if not subj_data:
        raise RuntimeError(f"No subject .mat files found under {data_root}")
    return subj_data


def build_pooled_splits(subj_data, seed=SPLIT_SEED):
    """
    Returns three lists of window-records (dicts with keys
    "subject", "trial", "start", "end", "label"), one list per split.
    """
    train_windows, val_windows, test_windows = [], [], []
    n_channels_ref = None

    for s, (data, events) in subj_data.items():
        n_channels, n_samples, n_trials = data.shape
        if n_channels_ref is None:
            n_channels_ref = n_channels
        elif n_channels != n_channels_ref:
            print(f"[warn] {s} has {n_channels} channels, expected {n_channels_ref}")

        subj_seed = (hash(s) ^ seed) & 0xFFFFFFFF
        train_ids, val_ids, test_ids = _split_trials(n_trials, seed=subj_seed)

        windows = subject_windows(data, events, n_trials=n_trials, trial_len=n_samples)
        for w in windows:
            rec = {"subject": s, **w}
            if w["trial"] in train_ids:
                train_windows.append(rec)
            elif w["trial"] in val_ids:
                val_windows.append(rec)
            else:
                test_windows.append(rec)

    return train_windows, val_windows, test_windows


class AASDWindowDataset(Dataset):
    """
    Each item: (eeg_window [C, T] float32 tensor, label int)

    Windows are z-scored per-channel using that window's own mean/std.
    This is a simple, self-contained normalisation choice; swap it for
    per-subject/global statistics if you want to match a different
    preprocessing convention.
    """

    def __init__(self, window_records, subj_data):
        self.records = window_records
        self.subj_data = subj_data  # dict subj -> (data, events)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        data, _ = self.subj_data[rec["subject"]]
        trial_idx = rec["trial"] - 1  # 0-indexed into the array
        window = data[:, rec["start"]:rec["end"], trial_idx]  # (C, T)

        mean = window.mean(axis=1, keepdims=True)
        std = window.std(axis=1, keepdims=True) + 1e-6
        window = (window - mean) / std

        x = torch.from_numpy(window.astype(np.float32))
        y = torch.tensor(rec["label"], dtype=torch.long)
        return x, y
