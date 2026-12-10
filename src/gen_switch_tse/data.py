"""Data for gen_switch_tse.

    python data.py        # cache/gen_switch_tse/{kmeans.npy, latent_stats.npz} (~3 MB, ~5 min on the GPU)

Everything else is built on the fly (no large caches: the disk is nearly full).

SPLIT / LABELS   cache/Encoder_NODE/listens.json (the split NODE_V2, switch_tse and flowtse use: StimList TrialID
                 val 3, 11, ..., 59; test 7, 15, ..., 61). Segments [start, end, side] at 128 Hz, side 0 = left
                 talker (audio channel 0), 1 = right; the lead-in before the first marker is unlabelled (-1).
EEG              cache/Encoder_NODE/eeg_S<n>.npy (60, 62, 7680): 0.5-32 Hz, z-scored, Euclidean-aligned, i.e. the
                 input NODE_V2 was trained on.
AUDIO            dataset/audio/mixed_NNN.wav (dichotic: the two talkers are clean references). Model input = the mono
                 sum left + right (spec: monaural mixture). Kept in memory as float16 (~0.2 GB).

Datasets
    RemixDataset   Stages 0-1 (no EEG): talker A from one channel of a train stimulus, interferer B from the OTHER
                   channel of another train stimulus (the other voice), random 320-aligned offsets, 0 +- 2.5 dB.
                   Stage 1 adds the generator target and a simulated gate: with p COND_SWITCH_P the target switches
                   from A to B at a random frame and the gate ramps from A's candidate to B's (width 0.1-1 s).
                   C.EXTRA_SPEECH_GLOB adds an external corpus (single-talker files) as further talkers.
    ListenDataset  Stages 2-3: one listen (subject x EEG trial), a CROP_S crop that is fully labelled, EEG with
                   EEG_WARMUP_S + ALIGN_D_S before and ALIGN_D_S after, the mono mixture, both clean talkers, the
                   attended-talker waveform, labels at 50 Hz, and a random 4 s generator sub-window.
"""
import glob
import json
import re

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import config as C

AUD_PER_EEG = C.SR // C.EEG_FS                          # 125 audio samples per EEG sample


def _eeg_grid():
    """Smallest EEG step whose audio offset is a multiple of HOP: 64 EEG samples = 8000 audio = 25 frames."""
    k = 1
    while (k * AUD_PER_EEG) % C.HOP:
        k += 1
    return k


EEG_GRID = _eeg_grid()


# ================================================================ listens / audio
def load_listens():
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    for l in listens:
        want = "test" if l["trial_id"] in C.TEST_TRIALS else ("val" if l["trial_id"] in C.VAL_TRIALS else "train")
        assert l["split"] == want, (l["subject"], l["trial"], l["split"], want)
        lab = np.full(C.TRIAL_SAMPLES, -1, np.int8)
        for s, e, side in l["segments"]:
            lab[s:e] = side
        l["labels"] = lab
    return listens


def read_wav(path, stereo=True):
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if fs != C.SR:
        from math import gcd
        g = gcd(int(fs), C.SR)
        x = resample_poly(x, C.SR // g, int(fs) // g, axis=0).astype(np.float32)
    if stereo and x.shape[1] != 2:
        raise ValueError(f"{path}: expected dichotic stereo")
    return x.T if stereo else x.mean(1, keepdims=True).T


def audio_path(mix_file):
    n = int(re.search(r"(\d+)", mix_file).group(1))
    return C.AUDIO_DIR / f"mixed_{n:03d}.wav"


class Audio:
    """Stimuli in memory: mix_file -> (2, N) float16 (row 0 = left talker, row 1 = right talker)."""

    def __init__(self, mix_files):
        self.wav = {}
        for m in sorted(set(mix_files)):
            x = read_wav(audio_path(m))[:, :C.TRIAL_WAV]
            self.wav[m] = np.pad(x, ((0, 0), (0, C.TRIAL_WAV - x.shape[1]))).astype(np.float16)

    def get(self, mix_file, start, n):
        return self.wav[mix_file][:, start:start + n].astype(np.float32)


def split_stimuli(listens, split):
    return sorted({l["mix_file"] for l in listens if l["split"] == split})


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-8))


# ================================================================ Stages 0-1: remixed talkers
class RemixDataset(Dataset):
    def __init__(self, audio, crop_s, length, seed=C.SEED, with_target=False, extra=None, fixed=False):
        self.audio, self.n, self.length, self.with_target = audio, int(crop_s * C.SR) // C.HOP * C.HOP, length, with_target
        self.stims = sorted(audio.wav)
        self.extra = extra or []                        # list of (N,) float16 arrays (single talkers)
        self.seed, self.fixed = seed, fixed
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.length

    def _talker(self, rng, stim=None, ch=None):
        if self.extra and stim is None and rng.random() < 0.5:
            x = self.extra[rng.integers(len(self.extra))]
            o = int(rng.integers(0, max(1, len(x) - self.n)))
            return np.pad(x[o:o + self.n].astype(np.float32), (0, max(0, self.n - len(x[o:o + self.n])))), None, None
        stim = stim if stim is not None else self.stims[rng.integers(len(self.stims))]
        ch = ch if ch is not None else int(rng.integers(2))
        o = int(rng.integers(0, (C.TRIAL_WAV - self.n) // C.HOP)) * C.HOP
        return self.audio.wav[stim][ch, o:o + self.n].astype(np.float32), stim, ch

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i)) if self.fixed else self.rng
        a, sa, ca = self._talker(rng)
        others = [s for s in self.stims if s != sa]
        b, _, _ = self._talker(rng, others[rng.integers(len(others))], 1 - ca if ca is not None else None)
        a, b = a / rms(a), b / rms(b) * 10 ** (rng.uniform(-C.GAIN_DB, C.GAIN_DB) / 20)
        level = 10 ** (rng.uniform(-30, -20) / 20) / rms(a + b)
        a, b = a * level, b * level
        out = dict(mix=a + b, a=a, b=b)
        if self.with_target:
            T = self.n // C.HOP
            noise = np.abs(rng.normal(0, C.COND_GATE_NOISE))
            g = np.full(T, 1 - min(noise, 0.45), np.float32)     # weight on A's candidate
            tgt = a.copy()
            if rng.random() < C.COND_SWITCH_P:
                k = int(rng.integers(T // 5, 4 * T // 5))
                width = rng.uniform(0.1, 1.0) * C.FS
                ramp = 1 / (1 + np.exp((np.arange(T) - k) / (width / 8)))
                g = (g * ramp + (1 - g) * (1 - ramp)).astype(np.float32)
                tgt[k * C.HOP:] = b[k * C.HOP:]
            out.update(tgt=tgt, g=g)
        return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in out.items()}


def load_extra():
    if not C.EXTRA_SPEECH_GLOB:
        return []
    files = sorted(glob.glob(C.EXTRA_SPEECH_GLOB, recursive=True))
    print(f"[data] {len(files)} extra speech files")
    return [read_wav(f, stereo=False)[0].astype(np.float16) for f in files]


# ================================================================ Stages 2-3: EEG listens
class ListenDataset(Dataset):
    """Random fully-labelled crops of the given listens (fixed=True: one deterministic crop per index)."""

    def __init__(self, listens, audio, crop_s, length, seed=C.SEED, train=True, fixed=False):
        self.audio, self.length, self.train, self.seed, self.fixed = audio, length, train, seed, fixed
        self.n_eeg = int(round(crop_s * C.EEG_FS)) // EEG_GRID * EEG_GRID
        self.pre = int(C.EEG_WARMUP_S * C.EEG_FS) + int(round(C.ALIGN_D_S * C.EEG_FS))
        self.post = int(round(C.ALIGN_D_S * C.EEG_FS))
        self.eeg = {}
        self.items = []                                 # (listen, [valid crop starts in EEG samples])
        for l in listens:
            lab = l["labels"]
            starts = np.arange(0, C.TRIAL_SAMPLES - self.n_eeg - self.post + 1, EEG_GRID)
            starts = starts[starts >= self.pre]
            ok = [o for o in starts if (lab[o:o + self.n_eeg] >= 0).all()]
            if ok:
                self.items.append((l, ok))
                if l["subject"] not in self.eeg:
                    self.eeg[l["subject"]] = np.load(C.NODE_CACHE / f"eeg_{l['subject']}.npy", mmap_mode="r")
        self.rng = np.random.default_rng(seed)
        self.mirror = None
        if train:
            from gate import node_modules
            self.mirror = node_modules()[0].MIRROR_PERM

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i)) if self.fixed else self.rng
        l, ok = self.items[rng.integers(len(self.items))]
        o = int(ok[rng.integers(len(ok))])
        eeg = self.eeg[l["subject"]][l["trial"], :, o - self.pre:o + self.n_eeg + self.post].astype(np.float32)
        if self.train:                                  # side-blind augmentation (as NODE_V2): candidates have no side
            if rng.random() < 0.5:
                eeg = eeg[self.mirror]
            eeg[rng.random(C.N_CH) < 0.1] = 0.0
            eeg = eeg + 0.05 * rng.standard_normal(eeg.shape).astype(np.float32)
        a0, n = o * AUD_PER_EEG, self.n_eeg * AUD_PER_EEG
        lr = self.audio.get(l["mix_file"], a0, n)       # (2, n) left / right talker
        T = n // C.HOP
        centres = (a0 + C.HOP * np.arange(T) + C.HOP // 2) // AUD_PER_EEG
        lab50 = l["labels"][centres].astype(np.int64)
        side = np.repeat(l["labels"][o:o + self.n_eeg], AUD_PER_EEG)
        tgt = np.where(side == 1, lr[1], lr[0])
        W = int(C.GEN_WIN_S * C.FS)
        w0 = int(rng.integers(0, T - W + 1))
        out = dict(eeg=eeg, mix=lr[0] + lr[1], left=lr[0], right=lr[1], tgt=tgt, lab=lab50)
        out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}
        out.update(subj=torch.tensor(int(l["subject"][1:]) - 1), w0=torch.tensor(w0))
        return out


# ================================================================ cache: k-means tokenizer + latent stats
@torch.no_grad()
def kmeans_gpu(x, k, iters=100, seed=C.SEED, chunk=50_000):
    """k-means++ init + Lloyd iterations on the GPU. x (N, D) tensor -> centroids (k, D), mean squared distance."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    n = x.shape[0]
    x2 = (x * x).sum(1)

    def dist(c):                                                 # (N,) min squared distance, (N,) argmin
        best_d, best_i = [], []
        for s in range(0, n, chunk):
            d = x2[s:s + chunk, None] - 2 * x[s:s + chunk] @ c.T + (c * c).sum(1)[None]
            v, i = d.min(1)
            best_d.append(v.clamp_min(0)); best_i.append(i)
        return torch.cat(best_d), torch.cat(best_i)

    cent = x[torch.randint(n, (1,), generator=g, device=x.device)]
    dmin = dist(cent)[0]
    for _ in range(k - 1):                                       # k-means++
        nxt = x[torch.multinomial(dmin / dmin.sum(), 1, generator=g)]
        cent = torch.cat([cent, nxt])
        d = (x2 - 2 * x @ nxt[0] + (nxt * nxt).sum())
        dmin = torch.minimum(dmin, d.clamp_min(0))
    for it in range(iters):
        d, a = dist(cent)
        sums = torch.zeros_like(cent).index_add_(0, a, x)
        cnt = torch.bincount(a, minlength=k).float()
        empty = cnt == 0
        cent = torch.where(empty[:, None], x[torch.randint(n, (k,), generator=g, device=x.device)],
                           sums / cnt.clamp_min(1)[:, None])
    return cent, d.mean().item()


def build_cache():
    from frontend import FrozenDAC, FrozenSSL
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    listens = load_listens()
    stims = split_stimuli(listens, "train")
    audio = Audio(stims)
    rng = np.random.default_rng(C.SEED)
    chunk = 20 * C.SR

    ssl = FrozenSSL(device=device)
    feats, per = [], C.KMEANS_FRAMES // (2 * len(stims)) + 1
    for m in stims:
        for ch in (0, 1):
            x = torch.from_numpy(audio.wav[m][ch].astype(np.float32)).to(device)
            hs = torch.cat([ssl(x[None, s:s + chunk], C.TOKEN_LAYER)[C.TOKEN_LAYER][0]
                            for s in range(0, C.TRIAL_WAV, chunk)]).float().cpu().numpy()
            feats.append(hs[rng.choice(len(hs), min(per, len(hs)), replace=False)])
        print(f"  ssl layer {C.TOKEN_LAYER}: {m}", flush=True)
    del ssl
    feats = np.concatenate(feats)[:C.KMEANS_FRAMES]
    cent, inertia = kmeans_gpu(torch.from_numpy(feats).float().to(device), C.N_CLUSTERS)
    np.save(C.CACHE_DIR / "kmeans.npy", cent.cpu().numpy().astype(np.float32))
    print(f"k-means: {C.N_CLUSTERS} clusters on {len(feats):,} frames, inertia/frame {inertia:.1f}")
    del cent

    codec = FrozenDAC(device)
    s1, s2, n = 0.0, 0.0, 0
    for m in stims:
        for ch in (0, 1):
            x = torch.from_numpy(audio.wav[m][ch].astype(np.float32)).to(device)
            for s in range(0, C.TRIAL_WAV, chunk):
                z = codec.encode(x[None, s:s + chunk])[0].double()
                s1, s2, n = s1 + z.sum(1), s2 + (z ** 2).sum(1), n + z.shape[1]
    mean = (s1 / n).cpu().numpy()
    std = np.sqrt((s2 / n).cpu().numpy() - mean ** 2) + 1e-5
    np.savez(C.CACHE_DIR / "latent_stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32))
    print(f"DAC latent stats over {n:,} frames -> {C.CACHE_DIR}")


if __name__ == "__main__":
    build_cache()
