"""Shared signal preprocessing for the AASD REVE scripts."""

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


SOURCE_HZ = 128
TARGET_HZ = 200
REVE_PATCH_SAMPLES = 200
REVE_PATCH_OVERLAP = 20
CLIP_STD = 15.0

# REVE was pretrained with z-scores computed over whole recordings. "subject"
# matches that (all trials of a subject form one session); "window" is the
# legacy per-window behaviour, kept for comparison.
NORMALIZATION_MODES = ("subject", "trial", "window")


def seconds_to_samples(seconds, sampling_hz=SOURCE_HZ, name="duration"):
    """Convert a positive duration to at least one integer sample."""
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    samples = round(seconds * sampling_hz)
    if samples < 1:
        raise ValueError(f"{name} is shorter than one sample at {sampling_hz} Hz")
    return samples


def reve_patch_layout(target_samples):
    """Return ``(patches, dropped_tail_samples)`` for REVE's 1 s / 0.1 s-overlap patching."""
    if target_samples < REVE_PATCH_SAMPLES:
        raise ValueError(
            f"REVE needs at least {REVE_PATCH_SAMPLES} samples at {TARGET_HZ} Hz"
        )
    step = REVE_PATCH_SAMPLES - REVE_PATCH_OVERLAP
    patches = (target_samples - REVE_PATCH_SAMPLES) // step + 1
    used = (patches - 1) * step + REVE_PATCH_SAMPLES
    return patches, target_samples - used


def validate_window_seconds(window_seconds):
    """Require a whole number of seconds, as REVE expects, and return the patch layout."""
    if not np.isfinite(window_seconds) or window_seconds < 1:
        raise ValueError("window_seconds must be at least 1 second")
    if abs(window_seconds - round(window_seconds)) > 1e-9:
        raise ValueError(
            "window_seconds must be a whole number of seconds; REVE patches are "
            "1 s long and shorter tails are silently discarded"
        )
    target_samples = round(window_seconds) * TARGET_HZ
    return reve_patch_layout(target_samples)


def preprocess_signal(signal, source_hz=SOURCE_HZ, target_hz=TARGET_HZ):
    """Resample and band-pass a continuous ``(channels, time)`` signal."""
    signal = np.asarray(signal)
    if signal.ndim != 2:
        raise ValueError("signal must have shape (channels, time)")
    if source_hz <= 1 or target_hz <= 1:
        raise ValueError("sampling frequencies must be greater than 1 Hz")

    if target_hz != source_hz:
        signal = resample_poly(signal, target_hz, source_hz, axis=1)

    high_hz = min(99.5, target_hz / 2 - 0.5)
    if high_hz <= 0.5:
        raise ValueError("target_hz is too low for the 0.5 Hz band-pass filter")
    sos = butter(4, [0.5, high_hz], btype="bandpass", fs=target_hz, output="sos")
    return sosfiltfilt(sos, signal, axis=1).astype(np.float32, copy=False)


def normalize_signal(signal, mean, std):
    """Z-score with the given channel statistics and clip at ``CLIP_STD``."""
    normalized = (signal - mean) / (std + 1e-6)
    return np.clip(normalized, -CLIP_STD, CLIP_STD).astype(np.float32, copy=False)


def normalize_window(window):
    """Channel-wise z-score and clip a preprocessed EEG window."""
    return normalize_signal(
        window, window.mean(axis=1, keepdims=True), window.std(axis=1, keepdims=True)
    )


def preprocess_trials(data, trials, normalization="subject"):
    """Filter and normalize selected 1-indexed trials of a ``(channels, time, trials)`` array.

    With ``"subject"`` normalization every trial is filtered to compute
    per-channel statistics over the whole recording, but only the requested
    trials are kept in memory. With ``"window"`` the trials are only filtered;
    pass the same mode to :func:`extract_window` to normalize each window.
    """
    if normalization not in NORMALIZATION_MODES:
        raise ValueError(f"unknown normalization mode: {normalization}")
    trials = set(trials)
    if normalization != "subject":
        processed = {trial: preprocess_signal(data[:, :, trial - 1]) for trial in trials}
        if normalization == "trial":
            processed = {
                trial: normalize_signal(
                    signal,
                    signal.mean(axis=1, keepdims=True),
                    signal.std(axis=1, keepdims=True),
                )
                for trial, signal in processed.items()
            }
        return processed

    processed = {}
    total = np.zeros((data.shape[0], 1), dtype=np.float64)
    total_squares = np.zeros_like(total)
    count = 0
    for trial in range(1, data.shape[2] + 1):
        signal = preprocess_signal(data[:, :, trial - 1])
        total += signal.sum(axis=1, keepdims=True, dtype=np.float64)
        total_squares += np.square(signal, dtype=np.float64).sum(axis=1, keepdims=True)
        count += signal.shape[1]
        if trial in trials:
            processed[trial] = signal
    mean = total / count
    std = np.sqrt(np.maximum(total_squares / count - mean**2, 0.0))
    return {
        trial: normalize_signal(signal, mean, std) for trial, signal in processed.items()
    }


def extract_window(
    preprocessed_trial,
    start_sample,
    window_samples,
    normalization="subject",
    source_hz=SOURCE_HZ,
    target_hz=TARGET_HZ,
):
    """Extract a source-coordinate window from a trial returned by :func:`preprocess_trials`."""
    target_start = round(start_sample * target_hz / source_hz)
    target_length = round(window_samples * target_hz / source_hz)
    target_stop = target_start + target_length
    if target_stop > preprocessed_trial.shape[1]:
        raise ValueError("window extends beyond the preprocessed trial")
    window = preprocessed_trial[:, target_start:target_stop]
    if normalization == "window":
        return normalize_window(window)
    return np.array(window, dtype=np.float32)


def preprocess_window(window, source_hz=SOURCE_HZ, target_hz=TARGET_HZ):
    """Compatibility helper for callers that only have an isolated window."""
    return normalize_window(preprocess_signal(window, source_hz, target_hz))
