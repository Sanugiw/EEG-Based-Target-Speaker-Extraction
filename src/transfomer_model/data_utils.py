"""
Parsing of AASD .mat files (EEG_new.data, EEG_new.event) into labelled
2-second (or whatever WINDOW_SEC is set to) windows for attention-switch
detection.

Label logic
-----------
Within a single 60 s trial, the subject's attended side switches several
times, marked by '179' (-> LEFT) and '184' (-> RIGHT) events. The time
between two consecutive switch events is a contiguous segment with a
single, known attended side. We:

    1. find every 179/184 event for a trial, sort by latency,
    2. treat [event_i.time, event_{i+1}.time) as one labelled segment
       (the last segment runs to the end of the trial),
    3. discard the stretch *before* the first switch event, since the
       attended side there is not established by any marker,
    4. cut each labelled segment into non-overlapping WINDOW_SAMPLES
       windows, dropping any leftover shorter than a full window.
"""

import numpy as np
import scipy.io as sio

from transfomer_model.config import (
    LABEL_MAP,
    LEFT_CODE,
    RIGHT_CODE,
    TRIAL_LEN_SAMPLES,
    WINDOW_SAMPLES,
    WINDOW_STRIDE,
)


def load_subject_mat(mat_path):
    """Load one subject's .mat file.

    Returns
    -------
    data   : np.ndarray, shape (n_channels, n_samples_per_trial, n_trials), float32
    events : np.ndarray, shape (n_events, 5), dtype=object
    """
    d = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    eeg = d["EEG_new"]
    data = np.asarray(eeg.data, dtype=np.float32)
    events = np.asarray(eeg.event, dtype=object)
    return data, events


def trial_switch_segments(events, trial_idx, trial_len=TRIAL_LEN_SAMPLES):
    """
    For one trial (1-indexed), return a list of
    (start_sample, end_sample, label) tuples describing the attended-side
    segments inside that trial, in LOCAL (trial-relative, 0-indexed)
    sample coordinates. `label` is 0 (Left) or 1 (Right).
    """
    rows = [r for r in events if int(r[4]) == trial_idx and str(r[0]) in (LEFT_CODE, RIGHT_CODE)]
    if not rows:
        return []

    trial_start_latency = (trial_idx - 1) * trial_len + 1
    rows = sorted(rows, key=lambda r: float(r[1]))

    switches = []
    for r in rows:
        rel = float(r[1]) - trial_start_latency
        rel = int(round(rel))
        rel = max(0, min(rel, trial_len))
        switches.append((rel, LABEL_MAP[str(r[0])]))

    segments = []
    for i, (start, label) in enumerate(switches):
        end = switches[i + 1][0] if i + 1 < len(switches) else trial_len
        if end > start:
            segments.append((start, end, label))
    return segments


def windows_from_segment(start, end, label, window_samples=WINDOW_SAMPLES, stride=WINDOW_STRIDE):
    """Non-overlapping (or strided) windows fully inside [start, end)."""
    if window_samples <= 0:
        raise ValueError("window_samples must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    out = []
    pos = start
    while pos + window_samples <= end:
        out.append((pos, pos + window_samples, label))
        pos += stride
    return out


def subject_windows(
    data,
    events,
    n_trials=None,
    trial_len=None,
    window_samples=WINDOW_SAMPLES,
    stride=WINDOW_STRIDE,
    transition_buffer_samples=0,
):
    """
    Build the full list of window descriptors for one subject.

    ``window_samples`` and ``stride`` are explicit so callers with a custom
    window duration do not silently retain the global configuration.  A
    transition buffer can be used to exclude the immediate post-switch EEG.

    Returns a list of dicts: {"trial": t, "start": s, "end": e, "label": l}
    The actual EEG slice is fetched lazily by the Dataset (see dataset.py).
    """
    if n_trials is None:
        n_trials = data.shape[2]
    if trial_len is None:
        trial_len = data.shape[1]
    if transition_buffer_samples < 0:
        raise ValueError("transition_buffer_samples must be non-negative")

    all_windows = []
    for trial_idx in range(1, n_trials + 1):
        segments = trial_switch_segments(events, trial_idx, trial_len=trial_len)
        for (start, end, label) in segments:
            start = min(start + transition_buffer_samples, end)
            for (ws, we, lb) in windows_from_segment(
                start,
                end,
                label,
                window_samples=window_samples,
                stride=stride,
            ):
                all_windows.append({"trial": trial_idx, "start": ws, "end": we, "label": lb})
    return all_windows
