"""Listens, audio, cached EEG features and 4 s training / evaluation windows.

Time grid. A window starts at t0 on a 0.5 s grid, which is an integer number of audio samples (8000), DAC frames (25),
EEG samples (64) and NODE_V2 frames (32), so every stream is exactly aligned. The EEG features are cut from
t0 - eeg_ctx_s so the causal resampler has history; they come from whole-trial NODE_V2 runs (recurrent state carried
from t = 0, never reset per window).

Target. The attended waveform switches sample-exactly between the left (ch 0) and right (ch 1) talker at the
179 (-> left, 0) / 184 (-> right, 1) markers, label per 16 kHz sample = label of its EEG sample. It is encoded by DAC
as a waveform (not assembled from per-talker latents). Windows lie after the first marker and after the 2 s warm-up,
so every sample has a label (the lead-in before the first marker is dropped, as in NODE_V2 / flowtse / saasdnet).
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .frozen import ROOT, load_folder

NODE_CACHE = ROOT / "cache" / "Encoder_NODE"


def label_timeline(segments, n=7680):
    lab = np.full(n, -1, np.int8)
    for s, e, side in segments:
        lab[s:e] = side
    return lab


class Data:
    """All labelled listens (listens.json of Encoder_NODE / NODE_V2), presented stimuli and EEG features."""

    def __init__(self, cfg, feats_path=None, load_audio=True):
        d = cfg["data"]
        self.sr, self.eeg_fs, self.node_fs, self.lat_fs = d["sr"], d["eeg_fs"], d["node_fs"], d["latent_fs"]
        self.win = int(d["win_s"] * self.sr)
        self.ctx_frames = int(d["eeg_ctx_s"] * self.node_fs)
        with open(NODE_CACHE / "listens.json") as f:
            self.listens = json.load(f)
        for i, l in enumerate(self.listens):
            l["idx"] = i
            l["labels"] = label_timeline(l["segments"])
        self.subjects = sorted({l["subject"] for l in self.listens}, key=lambda s: int(s[1:]))
        self.audio = {}
        if load_audio:
            st = load_folder("switch_tse", ["config", "data"])["data"]
            for m in sorted({l["mix_file"] for l in self.listens}):
                self.audio[m] = st.load_stereo(m)[:, :60 * self.sr]
        self.feats = np.load(feats_path, mmap_mode="r") if feats_path is not None else None

    def split(self, name):
        return [l for l in self.listens if l["split"] == name]

    # ------------------------------------------------------------ alignment helpers
    def label16(self, l, s0, n):
        """Attention label of audio samples [s0, s0 + n)."""
        return l["labels"][np.arange(s0, s0 + n) * self.eeg_fs // self.sr]

    def label50(self, l, s0, n_frames):
        """Label at the last sample of each DAC frame [s0 / 320, ...)."""
        hop = self.sr // self.lat_fs
        last = s0 + (np.arange(n_frames) + 1) * hop - 1
        return l["labels"][last * self.eeg_fs // self.sr]

    def streams(self, l, s0, n, lab=None):
        """mixture, attended, unattended (n,) for listen l from audio sample s0. lab: optional label override."""
        x = self.audio[l["mix_file"]][:, s0:s0 + n]
        lab = self.label16(l, s0, n) if lab is None else lab
        att = np.where(lab == 0, x[0], x[1])
        unatt = np.where(lab == 0, x[1], x[0])
        return x[0] + x[1], att, unatt

    def eeg_window(self, li, s0, n):
        """(ctx + n_frames, 66) features [e(64), ear logit, hazard logit] ending at the window's end."""
        f0 = s0 * self.node_fs // self.sr - self.ctx_frames
        f1 = (s0 + n) * self.node_fs // self.sr
        return np.asarray(self.feats[li, f0:f1], dtype=np.float32)

    def window_starts(self, l, d):
        """Valid window starts (audio samples) on the grid; switch flag per start."""
        grid = int(d["grid_s"] * self.sr)
        lo = int(d["warmup_s"] * self.sr)
        starts, flags = [], []
        for s0 in range(lo, 60 * self.sr - self.win + 1, grid):
            lab = l["labels"][s0 * self.eeg_fs // self.sr:(s0 + self.win) * self.eeg_fs // self.sr]
            if (lab < 0).any():
                continue
            starts.append(s0)
            flags.append(bool((lab != lab[0]).any()))
        return np.array(starts), np.array(flags)


class Windows(Dataset):
    """Training: random windows (p_switch with a switch inside). Evaluation: a fixed, balanced list."""

    def __init__(self, data, cfg, split, train=True, n_fixed=None, seed=0, ecapa=None):
        self.data, self.d, self.train, self.ecapa = data, cfg["data"], train, ecapa
        self.listens = data.split(split)
        self.items = {True: [], False: []}
        for l in self.listens:
            starts, flags = data.window_starts(l, self.d)
            for s, f in zip(starts, flags):
                self.items[bool(f)].append((l["idx"], int(s)))
        self.rng = np.random.default_rng(seed)
        if not train:
            rng = np.random.default_rng(seed)
            half = n_fixed // 2
            pick = lambda xs, k: [xs[i] for i in rng.choice(len(xs), size=min(k, len(xs)), replace=False)]
            self.fixed = pick(self.items[True], half) + pick(self.items[False], n_fixed - half)
        self.length = 10 ** 9 if train else len(self.fixed)

    def __len__(self):
        return self.length

    def oracle_cue(self, l, s0, lab50):
        """Diagnostic only: ECAPA of the talker attended at each frame, from 3 s windows outside this window."""
        emb = self.ecapa[l["mix_file"]]
        hop, win = int(0.5 * self.data.sr), int(3.0 * self.data.sr)
        starts = np.arange(emb.shape[1]) * hop
        ok = np.flatnonzero((starts + win <= s0) | (starts >= s0 + self.data.win))
        rng = self.rng if self.train else np.random.default_rng(s0 + l["idx"])
        k = int(rng.choice(ok))
        return emb[np.where(lab50 == 0, 0, 1), k]

    def get(self, li, s0, gain=1.0, eeg_li=None):
        data, n = self.data, self.data.win
        l = data.listens[li]
        mix, att, unatt = data.streams(l, s0, n)
        lab50 = data.label50(l, s0, n * data.lat_fs // data.sr)
        out = dict(mix=mix * gain, target=att * gain, other=unatt * gain,
                   feats=data.eeg_window(li if eeg_li is None else eeg_li, s0, n),
                   lab50=lab50.astype(np.int64), li=li, s0=s0)
        if self.ecapa is not None:
            out["cue"] = self.oracle_cue(l, s0, lab50).astype(np.float32)
        return {k: torch.as_tensor(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else torch.tensor(v)
                for k, v in out.items()}

    def __getitem__(self, i):
        if not self.train:
            return self.get(*self.fixed[i])
        if not hasattr(self, "_seeded"):
            info = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng(int(torch.initial_seed()) % 2 ** 32 + (info.id if info else 0))
            self._seeded = True
        sw = self.rng.random() < self.d["p_switch"] and len(self.items[True]) > 0
        li, s0 = self.items[sw][self.rng.integers(len(self.items[sw]))]
        g = 10 ** (self.rng.uniform(-self.d["gain_db"], self.d["gain_db"]) / 20)
        return self.get(li, s0, g)


def load_ecapa():
    z = np.load(ROOT / "cache" / "switch_tse" / "ecapa.npz")
    return {k: z[k] for k in z.files}
