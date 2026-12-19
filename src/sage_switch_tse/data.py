"""Listens, EEG, cached NODE_V2 evidence, switch targets and (for the oracle SI-SDR) loudness-normalised audio.
Reads AASD_Transformer files read-only. Decision grid = switch_tse's (a step every 0.25 s from 4.0 s to 60 s)."""
import json
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.dont_write_bytecode = True
import config as C


def load_listens():
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    for l in listens:
        want = "test" if l["trial_id"] in C.TEST_TRIALS else ("val" if l["trial_id"] in C.VAL_TRIALS else "train")
        assert l["split"] == want
        lab = np.full(C.TRIAL_SAMPLES, -1, np.int8)
        for a, b, side in l["segments"]:
            lab[a:b] = side
        l["labels"] = lab
        # true switches: contiguous segments with a different side; time in s
        l["switch_t"] = np.array([b / C.EEG_FS for (a, b, s), (a2, b2, s2) in zip(l["segments"][:-1], l["segments"][1:])
                                  if b == a2 and s != s2], np.float32)
    return listens


def load_eeg(listens):
    """(N, 62, 7680) float16 in listen order (RAM ~1 GB)."""
    cache, out = {}, np.empty((len(listens), C.N_CH, C.TRIAL_SAMPLES), np.float16)
    for i, l in enumerate(listens):
        if l["subject"] not in cache:
            cache[l["subject"]] = np.load(C.NODE_CACHE / f"eeg_{l['subject']}.npy", mmap_mode="r")
        out[i] = cache[l["subject"]][l["trial"]]
    return out


def load_evidence(listens):
    """NODE_V2 matching margin / hazard / target / valid / times on the decision grid (switch_tse's file)."""
    ev = np.load(C.EVIDENCE)
    for l in listens:
        key = f"{l['subject']}_t{l['trial']}"
        for name in ("margin", "haz", "target", "valid", "times"):
            l[name] = ev[f"{key}__{name}"]
        l["valid"] = l["valid"] > 0.5
        l["node_margin"], l["node_haz"] = l["margin"], l["haz"]
    return listens


def bump_target(switch_t, n, fs_out, lag_s=C.SW_LAG_S, sigma_s=C.SW_SIGMA_S):
    """(n,) soft switch target at fs_out: Gaussian at (switch time + lag_s), peak 1."""
    t = np.arange(n) / fs_out
    y = np.zeros(n, np.float32)
    for s in switch_t:
        y = np.maximum(y, np.exp(-0.5 * ((t - s - lag_s) / sigma_s) ** 2))
    return y


# ================================================================ audio (vendored from switch_tse/data.py)
def _active_db(x):
    n = int(0.02 * C.SR)
    e = (x[:len(x) // n * n].reshape(-1, n).astype(np.float64) ** 2).mean(1)
    db = 10 * np.log10(e + 1e-12)
    return float(10 * np.log10(e[db > db.max() - C.ACTIVE_RANGE_DB].mean() + 1e-12))


def load_norm(mix_file):
    """(2, N) 16 kHz, both talkers at TARGET_DB active level: row 0 = left talker, row 1 = right talker."""
    path = C.AUDIO_DIR / mix_file.replace("mix_", "mixed_")
    path = path if path.suffix == ".wav" else path.with_suffix(".wav")
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if fs != C.SR:
        x = resample_poly(x, C.SR, fs, axis=0).astype(np.float32)
    x = np.ascontiguousarray(x.T)
    g = np.array([10 ** ((C.TARGET_DB - _active_db(x[c])) / 20) for c in range(2)], np.float32)
    return x * g[:, None]


_AUDIO = {}


def audio8k(mix_file):
    if mix_file not in _AUDIO:
        _AUDIO[mix_file] = resample_poly(load_norm(mix_file), C.METRIC_SR, C.SR, axis=1).astype(np.float32)
    return _AUDIO[mix_file]


def step_index(times):
    """Last EEG sample (exclusive end) of each decision step: the detector may use EEG[:, :idx]."""
    return np.minimum(np.round(np.asarray(times) * C.EEG_FS).astype(int), C.TRIAL_SAMPLES)
