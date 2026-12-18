"""Windows with real past context, same-stimulus listener pairs, and the legacy fixed evaluation panels.

A window at s0 (0.5 s grid, >= 2 s warm-up, after the first marker, as the baseline) is extended by ctx_s of real
past audio and EEG: audio [s0 - ctx, s0 + 4 s) -> 250 DAC frames, of which the last 200 are scored. EEG features
start a further 1 s earlier for the frozen resampler's history ([s0 - ctx - 1 s, s0 + 4 s) = 384 NODE_V2 frames, start
on a multiple of 32 frames, so the resampler phase matches the baseline's global grid). The attended waveform is
switched sample by sample before it is encoded (Data.streams).
"""
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset

from ..solospeech.dataset import Data, Windows

PANEL_SEED = 1          # Windows(..., seed=1) = the baseline's 96-window val panel and eval_splits' 256-window panel


class Ctx:
    def __init__(self, data: Data, cfg):
        self.data = data
        self.ctx = int(cfg["data"]["ctx_s"] * data.sr)
        self.hist = data.node_fs                                     # 1 s extra EEG history for the resampler
        self.n = data.win + self.ctx
        self.T = self.n * data.lat_fs // data.sr                     # 250
        self.T_valid = data.win * data.lat_fs // data.sr             # 200

    def get(self, li, s0, gain=1.0, eeg_li=None, talker_gain=(1.0, 1.0)):
        d = self.data
        l = d.listens[li]
        a0 = s0 - self.ctx
        x = d.audio[l["mix_file"]][:, a0:a0 + self.n] * np.asarray(talker_gain, np.float32)[:, None]
        lab = d.label16(l, a0, self.n)
        att, other = np.where(lab == 0, x[0], x[1]), np.where(lab == 0, x[1], x[0])
        mix = x[0] + x[1]
        f1 = (s0 + d.win) * d.node_fs // d.sr
        f0 = a0 * d.node_fs // d.sr - self.hist
        assert f0 >= 0 and f0 % 32 == 0, (s0, f0)
        feats = np.asarray(d.feats[li if eeg_li is None else eeg_li, f0:f1], dtype=np.float32)
        lab50 = d.label50(l, a0, self.T)
        out = dict(mix=mix * gain, target=att * gain, other=other * gain, feats=feats, lab50=lab50.astype(np.int64),
                   lab16=d.label16(l, a0, self.n).astype(np.int64), li=li, s0=s0, eeg_li=li if eeg_li is None else eeg_li)
        return {k: torch.as_tensor(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else torch.tensor(v)
                for k, v in out.items()}


def collate(items):
    flat = [x for it in items for x in (it if isinstance(it, list) else [it])]
    return {k: torch.stack([x[k] for x in flat]) for k in flat[0]}


class TrainPairs(Dataset):
    """Each item is a list of 2 examples: a same-stimulus / same-start / same-gain pair of different listeners whose
    attention differs on >= pair_min_diff_s (probability p_pair, when one exists), else two independent windows."""

    def __init__(self, data, cfg, split="train"):
        self.c, self.d = Ctx(data, cfg), cfg["data"]
        base = Windows(data, data.cfg, split, train=True)
        self.items = base.items
        self.by_key = defaultdict(list)
        for f in (True, False):
            for li, s0 in self.items[f]:
                self.by_key[(data.listens[li]["mix_file"], s0)].append(li)
        self.min_diff = int(self.d["pair_min_diff_s"] * data.sr)
        self.rng = np.random.default_rng(0)
        self.stats = dict(pairs=0, singles=0)

    def __len__(self):
        return 10 ** 9

    def partner(self, li, s0):
        d = self.c.data
        l = d.listens[li]
        lab = d.label16(l, s0, d.win)
        cands = [o for o in self.by_key[(l["mix_file"], s0)] if o != li and d.listens[o]["subject"] != l["subject"]]
        self.rng.shuffle(cands)
        for o in cands:
            if (d.label16(d.listens[o], s0, d.win) != lab).sum() >= self.min_diff:
                return o
        return None

    def draw(self):
        sw = self.rng.random() < self.d["p_switch"]
        li, s0 = self.items[sw][self.rng.integers(len(self.items[sw]))]
        return li, s0, 10 ** (self.rng.uniform(-self.d["gain_db"], self.d["gain_db"]) / 20)

    def tg(self):
        t = self.d.get("talker_gain_db", 0.0)
        return tuple(10 ** (self.rng.uniform(-t, t, 2) / 20)) if t > 0 else (1.0, 1.0)

    def __getitem__(self, i):
        if not hasattr(self, "_seeded"):
            info = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng(int(torch.initial_seed()) % 2 ** 32 + (info.id if info else 0))
            self._seeded = True
        li, s0, g = self.draw()
        if self.rng.random() < self.d["p_pair"]:
            o = self.partner(li, s0)
            if o is not None:
                tg = self.tg()                                         # shared: the pair keeps one mixture
                return [self.c.get(li, s0, g, talker_gain=tg), self.c.get(o, s0, g, talker_gain=tg)]
        li2, s02, g2 = self.draw()
        return [self.c.get(li, s0, g, talker_gain=self.tg()), self.c.get(li2, s02, g2, talker_gain=self.tg())]


class Panel(Dataset):
    """Fixed balanced (switch / stable) window list of a split; seed 1 reproduces the legacy panels."""

    def __init__(self, data, cfg, split, n, seed=PANEL_SEED):
        self.c = Ctx(data, cfg)
        self.fixed = Windows(data, data.cfg, split, train=False, n_fixed=n, seed=seed).fixed

    def __len__(self):
        return len(self.fixed)

    def __getitem__(self, i):
        return self.c.get(*self.fixed[i])


def load_data(base_cfg, feats_path):
    data = Data(base_cfg, feats_path)
    data.cfg = base_cfg
    return data
