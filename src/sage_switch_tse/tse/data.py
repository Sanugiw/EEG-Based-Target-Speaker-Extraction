"""Data: stimuli, DAC latent statistics, Mel features for Stage 1.

    python data.py          # cache/switch_tse/v2/{latent_stats, mel_norm, mel_stats}.npz (~3 min)

Loudness (v2): each talker is scaled to the same active-speech level (TARGET_DB) and the mixture is re-made as their
sum. With SWITCH_TSE_NORMALIZE=0, every stage uses the released talker levels.

The generator (memgen.py) learns to extract the talker named by the talker memory, from the mono mixture left + right.
Training needs no EEG: the memory is the DAC latents of 3 s of the target talker from ANOTHER part of the same
stimulus (as the memory would hold it at test time), with some of the other talker leaked in.

CACHE (cache/switch_tse/v2)
    mel_norm.npz       "<mix_file>" -> (2, 28, 7680) float16: SGAD/NODE_V2's 28-band log-Mel at 128 Hz of the normalised
                       left / right talker, standardised per band with TRAIN-stimulus statistics (mel_stats.npz)
    latent_stats.npz   mean / std per DAC latent channel (train stimuli, mixtures and talkers)

Splits by StimList TrialID, as every TSE folder (val 3, 11, ..., 59; test 7, 15, ..., 61; train = the other 46,
mix_100 / mix_200 included: never presented, but clean two-talker audio).
"""
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal
from scipy.signal import resample_poly

import config as C


# ================================================================ stimuli
def stimuli():
    """[(mix_file, trial_id, split)] for every StimList row."""
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    out = []
    for _, r in df.iterrows():
        tid = int(r["TrialID"])
        split = "test" if tid in C.TEST_TRIALS else ("val" if tid in C.VAL_TRIALS else "train")
        out.append((str(r["MixFile"]).strip(), tid, split))
    return out


def load_stereo(mix_file):
    """(2, N) float32 at 16 kHz: row 0 = left talker, row 1 = right talker."""
    path = C.AUDIO_DIR / mix_file.replace("mix_", "mixed_")
    if path.suffix != ".wav":
        path = path.with_suffix(".wav")
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if fs != C.SR:
        x = resample_poly(x, C.SR, fs, axis=0).astype(np.float32)
    return np.ascontiguousarray(x.T)


def active_db(x):
    """Active-speech level (dB re full scale) of a 16 kHz signal: 20 ms frames within ACTIVE_RANGE_DB of the loudest."""
    n = int(0.02 * C.SR)
    e = (x[:len(x) // n * n].reshape(-1, n).astype(np.float64) ** 2).mean(1)
    db = 10 * np.log10(e + 1e-12)
    return float(10 * np.log10(e[db > db.max() - C.ACTIVE_RANGE_DB].mean() + 1e-12))


def normalize_stereo(x):
    """Both talkers to TARGET_DB active level (C.NORMALIZE), else unchanged."""
    if not C.NORMALIZE:
        return x
    g = np.array([10 ** ((C.TARGET_DB - active_db(x[c])) / 20) for c in range(2)], np.float32)
    return x * g[:, None]


def load_norm(mix_file):
    return normalize_stereo(load_stereo(mix_file))


class Audio:
    """All stimuli in memory (16 kHz, float32, ~0.5 GB) at the configured loudness."""

    def __init__(self, splits=("train", "val", "test")):
        self.items = [s for s in stimuli() if s[2] in splits]
        self.wav = {m: load_norm(m) for m, _, _ in self.items}

    def split(self, name):
        return [m for m, _, s in self.items if s == name]


# ================================================================ Mel features (SGAD / NODE_V2 speech input, copied from saasdnet)
def _mel_filterbank(n_fft, sr, n_mels, fmin, fmax):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((freqs - lo) / max(ce - lo, 1e-8), (hi - freqs) / max(hi - ce, 1e-8)))
    return fb


_FB = _mel_filterbank(512, C.SR, 28, 50.0, 5000.0)


def mel128(wav):
    """(N,) 16 kHz -> (28, N / 125) log-Mel, frame i centred at i / 128 s (saasdnet's mel_features)."""
    hop = C.SR // C.EEG_FS
    _, _, Z = signal.stft(wav, fs=C.SR, nperseg=512, noverlap=512 - hop, boundary="zeros", padded=True)
    return np.log(_FB @ (np.abs(Z) ** 2) + 1e-8)[:, :len(wav) // hop].astype(np.float32)


def mel_stats():
    z = np.load(C.CACHE_DIR / "mel_stats.npz")
    return z["mu"], z["sd"]


def load_mel_norm():
    z = np.load(C.CACHE_DIR / "mel_norm.npz")
    return {k: z[k].astype(np.float32) for k in z.files}


def build_cache(part="all"):
    """part: "mel" (CPU only: normalised Mel for Stage 1) or "all" (+ DAC latent stats)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    audio = Audio()
    n = C.TRIAL_SAMPLES
    raw = {m: np.stack([np.pad(mm, ((0, 0), (0, max(0, n - mm.shape[1]))), mode="edge")[:, :n]
                        for mm in (mel128(audio.wav[m][0]), mel128(audio.wav[m][1]))]) for m, _, _ in audio.items}
    tr = np.concatenate([raw[m].transpose(0, 2, 1).reshape(-1, 28) for m in audio.split("train")])
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    np.savez(C.CACHE_DIR / "mel_stats.npz", mu=mu, sd=sd)
    np.savez(C.CACHE_DIR / "mel_norm.npz", **{m: ((v - mu[None, :, None]) / sd[None, :, None]).astype(np.float16)
                                              for m, v in raw.items()})
    levels = "equalised levels" if C.NORMALIZE else "original levels"
    print(f"  Mel features of {len(raw)} stimuli at {levels} -> mel_norm.npz", flush=True)
    if part == "mel":
        return
    from model import FrozenDAC
    dac = FrozenDAC(device)
    acc, n = 0, 0
    for m in audio.split("train")[:12]:
        x = torch.from_numpy(audio.wav[m][:, :30 * C.SR]).to(device)
        z = dac.encode(torch.stack([x[0] + x[1], x[0], x[1]]))          # (3, D, T)
        z = z.permute(1, 0, 2).reshape(z.shape[1], -1).double()
        acc = acc + torch.stack([z.sum(1), (z ** 2).sum(1)])
        n += z.shape[1]
    mean = acc[0] / n
    std = (acc[1] / n - mean ** 2).clamp_min(1e-8).sqrt()
    np.savez(C.CACHE_DIR / "latent_stats.npz", mean=mean.float().cpu().numpy(), std=std.float().cpu().numpy())
    print(f"Done -> {C.CACHE_DIR}/latent_stats.npz (mean |mu| {mean.abs().mean():.3f}, "
          f"mean sd {std.mean():.3f})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "mel"], default="all")
    build_cache(ap.parse_args().part)
