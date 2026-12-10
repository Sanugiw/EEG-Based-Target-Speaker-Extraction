"""Data: loudness-normalised stimuli, voice photos (ECAPA), full-track DAC latents (voice memory banks), training crops.

    python data.py          # cache/gen_switch_tse/ndf/: latent_stats, ecapa, mel_stats (copied from switch_tse v2,
                            # the warm-start generator was trained with them) + latents/<mix>.npy (~0.8 GB, GPU, ~2 min)

Loudness (as switch_tse v2): both talkers to the same active level, the mixture re-made as their sum.

CACHE (cache/gen_switch_tse/ndf)
    latent_stats.npz      mean / std per DAC latent channel (switch_tse v2)
    ecapa.npz             "<mix_file>" -> (2, n_win, 192) photos of the left / right talker, 3 s windows every 0.5 s
    mel_stats.npz         28-band log-Mel statistics of NODE_V2's speech input (brain side, switch_tse v2)
    latents/<mix>.npy     (2, T, 1024) float16: standardised DAC latents of the left / right talker over the whole track

Training crops (Crops): 4 s of a two-talker mixture. With P_REMIX the man of one training stimulus is mixed with
the woman of another (the stimuli are clean separate tracks), else the real stimulus. The two talkers go to lanes A
and B in random order (so the model cannot learn "A = the man"). Each lane's voice memory = a photo of that talker
from a 3 s window that does not overlap the crop + a bank of 2-8 s of its latents that does not overlap the crop,
both spoiled a little (leak of the other voice, noise, bank swaps, dropped bank), as a self-made memory would be.
With P_DROP neither lane gets a memory and both targets are the mixture.
"""
import shutil

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import config as C


# ================================================================ stimuli
def stimuli():
    """[(mix_file, trial_id, split, male_channel)] for every StimList row."""
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    out = []
    for _, r in df.iterrows():
        tid = int(r["TrialID"])
        split = "test" if tid in C.TEST_TRIALS else ("val" if tid in C.VAL_TRIALS else "train")
        male = 0 if str(r["EarCondition"]).strip().lower().startswith("left male") else 1
        out.append((str(r["MixFile"]).strip(), tid, split, male))
    return out


def load_stereo(mix_file):
    """(2, N) float32 at 16 kHz: row 0 = left talker, row 1 = right talker."""
    path = (C.AUDIO_DIR / mix_file.replace("mix_", "mixed_")).with_suffix(".wav")
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if fs != C.SR:
        x = resample_poly(x, C.SR, fs, axis=0).astype(np.float32)
    return np.ascontiguousarray(x.T)


def active_db(x):
    n = int(0.02 * C.SR)
    e = (x[:len(x) // n * n].reshape(-1, n).astype(np.float64) ** 2).mean(1)
    db = 10 * np.log10(e + 1e-12)
    return float(10 * np.log10(e[db > db.max() - C.ACTIVE_RANGE_DB].mean() + 1e-12))


def normalize_stereo(x):
    if not C.NORMALIZE:
        return x
    g = np.array([10 ** ((C.TARGET_DB - active_db(x[c])) / 20) for c in range(2)], np.float32)
    return x * g[:, None]


def load_norm(mix_file):
    return normalize_stereo(load_stereo(mix_file))


class Audio:
    """Stimuli in memory (16 kHz, float32), loudness-normalised."""

    def __init__(self, splits=("train", "val", "test")):
        self.items = [s for s in stimuli() if s[2] in splits]
        self.wav = {m: load_norm(m) for m, _, _, _ in self.items}
        self.male = {m: male for m, _, _, male in self.items}

    def split(self, name):
        return [m for m, _, s, _ in self.items if s == name]


# ================================================================ voice photos
def ecapa_model(device):
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=C.ECAPA_SOURCE, savedir=str(C.CKPT_DIR / "ecapa"),
                                          run_opts={"device": device})


@torch.no_grad()
def embed(model, wav):
    """(B, N) 16 kHz -> (B, 192) L2-normalised ECAPA embeddings."""
    e = model.encode_batch(wav).squeeze(1)
    return torch.nn.functional.normalize(e, dim=-1)


def load_ecapa():
    z = np.load(C.CACHE_DIR / "ecapa.npz")
    return {k: z[k] for k in z.files}


# ================================================================ NODE_V2 speech input (brain side), copied from switch_tse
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
    """(N,) 16 kHz -> (28, N / 125) log-Mel, frame i centred at i / 128 s."""
    hop = C.SR // C.EEG_FS
    _, _, Z = signal.stft(wav, fs=C.SR, nperseg=512, noverlap=512 - hop, boundary="zeros", padded=True)
    return np.log(_FB @ (np.abs(Z) ** 2) + 1e-8)[:, :len(wav) // hop].astype(np.float32)


def mel_stats():
    z = np.load(C.CACHE_DIR / "mel_stats.npz")
    return z["mu"], z["sd"]


# ================================================================ latents
def load_latents(mixes):
    """{mix: (2, T, 1024) float16 memory-mapped standardised latents}."""
    return {m: np.load(C.CACHE_DIR / "latents" / f"{m.replace('.wav', '')}.npy", mmap_mode="r") for m in mixes}


@torch.no_grad()
def encode_track(dac, norm, wav, device, chunk_s=10.0, ctx_s=1.0):
    """Whole track (N,) -> (T, 1024) standardised latents, encoded in chunks with 1 s of context each side."""
    n_f = len(wav) // C.HOP
    ch, ctx = int(chunk_s * C.CODEC_RATE), int(ctx_s * C.CODEC_RATE)
    out = []
    for f0 in range(0, n_f, ch):
        f1 = min(n_f, f0 + ch)
        a, b = max(0, f0 - ctx), min(n_f, f1 + ctx)
        z = norm(dac.encode(torch.from_numpy(wav[a * C.HOP:b * C.HOP]).to(device)[None]))[0]   # (T', D)
        out.append(z[f0 - a:f0 - a + (f1 - f0)].cpu())
    return torch.cat(out).numpy().astype(np.float16)


def build_cache():
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("latent_stats.npz", "ecapa.npz", "mel_stats.npz"):
        if not (C.CACHE_DIR / name).exists():
            shutil.copy2(C.ST_CACHE / name, C.CACHE_DIR / name)
            print(f"  {name}: copied from {C.ST_CACHE}", flush=True)
    audio = Audio()
    ecapa = load_ecapa()
    missing = [m for m, _, _, _ in audio.items if m not in ecapa]
    assert not missing, f"ecapa.npz lacks {missing[:3]}"
    (C.CACHE_DIR / "latents").mkdir(exist_ok=True)
    todo = [(m, split) for m, _, split, _ in audio.items
            if not (C.CACHE_DIR / "latents" / f"{m.replace('.wav', '')}.npy").exists()]
    if not todo:
        print(f"latents: all {len(audio.items)} stimuli cached -> {C.CACHE_DIR}")
        return
    from model import FrozenDAC, LatentNorm
    device = C.DEVICE
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    for m, split in todo:
        path = C.CACHE_DIR / "latents" / f"{m.replace('.wav', '')}.npy"
        z = np.stack([encode_track(dac, norm, audio.wav[m][c], device) for c in range(2)])
        np.save(path, z)
        print(f"  {m} ({split}): latents {z.shape}", flush=True)
    print(f"Done -> {C.CACHE_DIR}")


# ================================================================ training crops
def _photo_index(emb_starts, s, n, rng):
    """A 3 s photo window that does not overlap [s, s + n) samples: random (rng) or nearest (rng None)."""
    ok = np.flatnonzero((emb_starts + C.ENR_WIN_S * C.SR <= s) | (emb_starts >= s + n))
    if rng is not None:
        return int(rng.choice(ok))
    return int(ok[np.argmin(np.abs(emb_starts[ok] + C.ENR_WIN_S * C.SR / 2 - (s + n / 2)))])


def bank_start(T, f, L, rng):
    """Start frame of an L-frame bank in a T-frame track, not overlapping the window [f, f + WIN_F): random (rng) or
    the frames just before the window (else just after) when rng is None."""
    ok = np.concatenate([np.arange(0, max(0, f - L + 1)), np.arange(f + C.WIN_F, max(f + C.WIN_F, T - L + 1))])
    if rng is not None:
        return int(rng.choice(ok))
    return int(f - L) if f - L >= 0 else int(f + C.WIN_F)


class Crops(Dataset):
    """-> mix (N,), tgt (2, N), c (2, 192), has_c (bool), bank (2, BANK_F, 1024) float16, blen (2,) int."""

    def __init__(self, audio, mixes, ecapa, lat, length, train=True, seed=C.SEED, p_drop=None):
        self.audio, self.mixes, self.ecapa, self.lat = audio, mixes, ecapa, lat
        self.length, self.train = length, train
        self.p_drop = (C.P_DROP if train else 0.0) if p_drop is None else p_drop
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = self.rng if self.train else np.random.default_rng(C.SEED + 1000 + i)
        M = self.mixes
        if self.train and rng.random() < C.P_REMIX:            # man of one stimulus + woman of another
            mm, mf = M[rng.integers(len(M))], M[rng.integers(len(M))]
            tracks = [(mm, self.audio.male[mm]), (mf, 1 - self.audio.male[mf])]
            starts = [int(rng.integers(0, (self.audio.wav[m].shape[1] - C.WIN_N) // C.HOP)) * C.HOP for m, _ in tracks]
        else:
            m = M[rng.integers(len(M))]
            tracks = [(m, 0), (m, 1)]
            s = int(rng.integers(0, (self.audio.wav[m].shape[1] - C.WIN_N) // C.HOP)) * C.HOP
            starts = [s, s]
        if self.train:
            order = rng.permutation(2)                           # random lane names
            tracks, starts = [tracks[k] for k in order], [starts[k] for k in order]
            g = 10 ** (rng.uniform(-C.GAIN_DB, C.GAIN_DB) / 20)
            gains = [g * 10 ** (rng.uniform(-C.TALKER_DB, C.TALKER_DB) / 20) for _ in range(2)]
        else:
            gains = [1.0, 1.0]
        tgt = np.stack([self.audio.wav[m][c, s:s + C.WIN_N] * gk for (m, c), s, gk in zip(tracks, starts, gains)])
        mix = tgt.sum(0)

        # voice photos
        ph = []
        for (m, c), s in zip(tracks, starts):
            e = self.ecapa[m][c]
            ph.append(e[_photo_index(np.arange(len(e)) * C.ENR_HOP_S * C.SR, s, C.WIN_N, rng if self.train else None)])
        ph = np.stack(ph)
        if self.train:
            a = rng.uniform(0, C.LEAK_MAX, 2)[:, None]
            ph = (1 - a) * ph + a * ph[::-1] + C.EMB_NOISE * rng.standard_normal(ph.shape)
            ph /= np.linalg.norm(ph, axis=1, keepdims=True) + 1e-8

        # voice banks
        bank = np.zeros((2, C.BANK_F, C.LATENT_DIM), np.float16)
        blen = np.zeros(2, np.int64)
        for k, ((m, c), s) in enumerate(zip(tracks, starts)):
            z = self.lat[m]
            T, f = z.shape[1], s // C.HOP
            if self.train and rng.random() < C.BANK_DROP:
                continue
            L = int(rng.integers(int(C.BANK_MIN_S * C.CODEC_RATE), C.BANK_F + 1)) if self.train else C.BANK_F
            b0 = bank_start(T, f, L, rng if self.train else None)
            v = np.array(z[c, b0:b0 + L], np.float32)
            if self.train:
                q = int(rng.uniform(0, C.BANK_SWAP_MAX) * L)
                if q:                                            # a stretch of the other voice
                    mo, co = tracks[1 - k]
                    zo = self.lat[mo]
                    o0 = int(rng.integers(0, zo.shape[1] - q))
                    p0 = int(rng.integers(0, L - q + 1))
                    v[p0:p0 + q] = zo[co, o0:o0 + q]
                v += rng.uniform(0, C.BANK_NOISE_MAX) * rng.standard_normal(v.shape).astype(np.float32)
            bank[k, :L], blen[k] = v, L

        has_c = not (rng.random() < self.p_drop)
        if not has_c:
            tgt = np.stack([mix, mix])
            blen[:] = 0
        f = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
        return dict(mix=f(mix), tgt=f(tgt), c=f(ph), has_c=torch.tensor(has_c), bank=torch.from_numpy(bank),
                    blen=torch.from_numpy(blen))


if __name__ == "__main__":
    build_cache()
