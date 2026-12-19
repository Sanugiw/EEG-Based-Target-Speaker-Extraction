"""Speech features for the tracking head: per-ear envelopes at 64 Hz -> cache/direction_aad/track_audio.npz.

Per ear channel (0 = left, 1 = right) of every presented mixture:
  STFT magnitude (16 kHz, n_fft 1024, hop 250 -> 64 Hz), compressed with power 0.6,
  broadband envelope + 8 log-spaced band envelopes (100-4000 Hz),
  half-wave-rectified derivative of each (onsets)        -> 18 features,
  zero-phase 1-8 Hz band-pass (the stimulus is known in full), z-scored per stimulus and feature.
Feature 0 is the broadband envelope (the ridge baseline target).

Check: the broadband envelope must align at lag 0 with the Mel energy of cache/audio_feats.npz, which the
other pipelines already align to the EEG triggers.

Run from the project root:  .venv/bin/python -m src.direction_aad.track_audio
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from src.Encoder_NODE.config import CACHE_DIR

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = ROOT / "dataset" / "audio"
OUT = ROOT / "cache" / "direction_aad" / "track_audio.npz"
SR, N_FFT, HOP = 16000, 1024, 250
FS = SR // HOP                                   # 64 Hz, the NODE_V2 frame rate
FRAMES = 60 * FS                                 # 3840 per 60 s trial
N_BANDS = 8
N_FEAT = 2 * (1 + N_BANDS)


def envelopes(x):
    """x (samples,) -> (N_FEAT, FRAMES) float32."""
    pad = N_FFT // 2
    x = np.pad(x.astype(np.float64), (pad, pad))
    idx = np.arange(FRAMES)[:, None] * HOP + np.arange(N_FFT)[None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)) ** 0.6        # (FRAMES, bins)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    edges = np.geomspace(100, 4000, N_BANDS + 1)
    bands = [spec[:, (freqs >= 100) & (freqs < 4000)].sum(1)]
    bands += [spec[:, (freqs >= lo) & (freqs < hi)].sum(1) for lo, hi in zip(edges[:-1], edges[1:])]
    env = np.stack(bands)                                                         # (9, FRAMES)
    onset = np.maximum(np.diff(env, axis=1, prepend=env[:, :1]), 0)
    feats = np.concatenate([env, onset])
    sos = butter(2, [1, 8], btype="band", fs=FS, output="sos")
    feats = sosfiltfilt(sos, feats, axis=1)
    feats = (feats - feats.mean(1, keepdims=True)) / (feats.std(1, keepdims=True) + 1e-8)
    return feats.astype(np.float32)


def alignment_lag(feats, mel128):
    """Lag (frames at 64 Hz) of the maximum correlation between our envelope and the cached Mel energy."""
    ref = mel128.sum(0)                                                           # (7680,) at 128 Hz
    ref = ref[: 2 * FRAMES].reshape(FRAMES, 2).mean(1)
    ref = sosfiltfilt(butter(2, [1, 8], btype="band", fs=FS, output="sos"), ref)
    a = (feats[0] - feats[0].mean()) / feats[0].std()
    b = (ref - ref.mean()) / ref.std()
    lags = np.arange(-32, 33)
    corr = [np.mean(a[max(0, l):FRAMES + min(0, l)] * b[max(0, -l):FRAMES - max(0, l)]) for l in lags]
    return int(lags[int(np.argmax(corr))]), float(np.max(corr))


def main():
    listens = json.loads((CACHE_DIR / "listens.json").read_text())
    mixes = sorted({row["mix_file"] for row in listens})
    trigger = {row["mix_file"]: row["trigger"] for row in listens}
    cached = np.load(ROOT / "cache" / "audio_feats.npz")
    out, report = {}, {}
    for mix in mixes:
        wav, sr = sf.read(AUDIO_DIR / mix.replace("mix_", "mixed_"), dtype="float32")
        if sr != SR or wav.ndim != 2 or wav.shape[1] != 2:
            raise ValueError(f"{mix}: expected 16 kHz stereo, got {sr} Hz {wav.shape}")
        feats = np.stack([envelopes(wav[:, ch]) for ch in (0, 1)])               # (2, N_FEAT, FRAMES)
        out[mix] = feats
        lags = [alignment_lag(feats[ch], cached[str(trigger[mix])][ch]) for ch in (0, 1)]
        report[mix] = lags
        if any(lag != 0 for lag, _ in lags):
            raise ValueError(f"{mix}: envelope misaligned with cache/audio_feats.npz, lags {lags}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    corr = np.array([c for lags in report.values() for _, c in lags])
    print(f"{len(out)} mixtures -> {OUT} ({OUT.stat().st_size / 2**20:.1f} MB); all aligned at lag 0, "
          f"envelope vs cached Mel energy r = {corr.mean():.3f} (min {corr.min():.3f})")


if __name__ == "__main__":
    main()
