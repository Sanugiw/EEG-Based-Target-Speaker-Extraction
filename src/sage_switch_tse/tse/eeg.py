"""The EEG side of switch_tse: an adapted copy of the NODE_V2 parts this pipeline uses (src/NODE_V2 is not imported
and not changed).

Copied from src/NODE_V2/model.py, for the trained run C.NODE_RUN (time branch "conv", switch branch "fs"):
    subject adapter -> conv front-end (62 -> 32 spatial filters, causal multi-resolution convs, 128 -> 64 Hz)
    -> fast GRU -> e(t) (64-d, 64 Hz)            the EEG embedding the matcher compares with speech
    -> slow GRU on the fast state -> hazard h(t)  switch logit from the EEG alone ("when", not "which talker")
    speech tower (28-band log-Mel at 128 Hz -> 64-d at 64 Hz) and matcher (Pearson over a window, learned weights
    over 0-0.5 s of EEG lag), unchanged.
Parameter names are NODE_V2's, so its checkpoint loads strictly (its unused heads are skipped).

Adapted for this use case:
    - only the pieces above (no attention time branch, spectral branch, ear head, tracker, fusion probe, forecaster)
    - EEGEvidence.evidence(): the switching module's inputs on its decision grid (a step every 0.25 s from the
      last 2 s): scores of two streams, margin = stream 0 - stream 1, hazard averaged over the last 0.25 s. The two
      streams are the clean talkers in Stage 1 and the generator's output and remainder in the closed loop.
    - EEGStore: the shared EEG cache (cache/Encoder_NODE, read only) without NODE_V2's data module
    - decision targets / window labels / decision times on that grid
In Stage 1 (switching.py) the speech tower, matcher, e(t) head and hazard head are trained further in this copy; the
weights are saved in checkpoints/switch_tse/v2/, never back into NODE_V2.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

WIN = int(C.DEC_WIN_S * C.MODEL_FS)                             # 128 frames: the 2 s matching window
HOP = int(C.DEC_HOP_S * C.MODEL_FS)                             # 16 frames: a decision every 0.25 s
N0 = int(C.WARMUP_S * C.MODEL_FS)                               # 128 warm-up frames that are never scored


def cpad(x, n):
    return F.pad(x, (n, 0))


class ChanNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):                                       # (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class SubjectAdapter(nn.Module):
    def __init__(self, n_subjects, n_ch):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(n_ch).repeat(n_subjects, 1, 1))

    def forward(self, x, subj):
        return torch.bmm(self.weight[subj], x)


class MultiResCausal(nn.Module):
    """SAASDNet's gated multi-resolution block, causal (as in Encoder_NODE / NODE_V2)."""
    SPECS = ((3, 1), (7, 2), (15, 4))

    def __init__(self, c, d_out):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(c, c, k, dilation=d, groups=c) for k, d in self.SPECS)
        self.pads = [(k - 1) * d for k, d in self.SPECS]
        self.gate = nn.Conv1d(3 * c, 3, 1)
        self.pw, self.res = nn.Conv1d(c, d_out, 1), nn.Conv1d(c, d_out, 1)

    def forward(self, x):
        f = [conv(cpad(x, p)) for conv, p in zip(self.convs, self.pads)]
        w = torch.softmax(self.gate(torch.cat(f, 1)), 1)
        return self.pw(sum(w[:, i:i + 1] * f[i] for i in range(3))) + self.res(x)


class ConvTime(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv1d(C.N_CH, C.N_VIRTUAL, 1)
        self.mr = MultiResCausal(C.N_VIRTUAL, C.D_FEAT)
        self.down = nn.Conv1d(C.D_FEAT, C.D_FEAT, 2, stride=2)
        self.norm = ChanNorm(C.D_FEAT)
        self.drop = nn.Dropout(C.EEG_DROPOUT)
        self.ctrl = nn.Sequential(nn.Linear(C.D_FEAT, C.K_CTRL), nn.LayerNorm(C.K_CTRL))

    def forward(self, x):                                       # (B, 62, T) -> (B, T64, K_CTRL)
        h = self.drop(self.norm(self.down(F.gelu(self.mr(self.spatial(x))))))
        return self.ctrl(h.transpose(1, 2))


def fir_taps():
    from scipy.signal import firwin
    taps = np.stack([firwin(C.BP_TAPS, [lo, hi], pass_zero=False, fs=C.EEG_FS) for lo, hi in C.BP_BANDS])
    return torch.tensor(taps, dtype=torch.float32)[:, None]


def band_power(x, taps, avg_n):
    """(B, 62, T) at 128 Hz -> causal log band power (B, 62, nb, T64); frame j ends at sample 2j + 1."""
    B, E, T = x.shape
    y = F.conv1d(cpad(x.reshape(B * E, 1, T), C.BP_TAPS - 1), taps)
    p = F.avg_pool1d(cpad(y * y, avg_n - 1), avg_n, stride=1)[..., 1::2]
    return torch.log(p + 1e-4).view(B, E, len(C.BP_BANDS), -1)


class EarHead(nn.Module):
    """Side-aware attended-ear head (copied from NODE_V2's EarHead, run C.SIDE_RUN): signed lateralization
    left - right band power over the 27 mirrored electrode pairs, a small causal GRU, concatenated with the fast
    state. Output: logit per 64 Hz frame, > 0 = right ear."""

    def __init__(self):
        super().__init__()
        self.register_buffer("taps", fir_taps())
        self.register_buffer("left", torch.tensor(C.LEFT_IDX))
        self.register_buffer("right", torch.tensor(C.RIGHT_IDX))
        self.avg_n = int(C.BP_AVG_S * C.EEG_FS)
        n = len(C.LEFT_IDX) * len(C.BP_BANDS)
        self.lat = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 32), nn.GELU(), nn.Dropout(C.EEG_DROPOUT))
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(32 + C.D_FAST), nn.Linear(32 + C.D_FAST, 1))

    def forward(self, eeg, zf_full):
        bp = band_power(eeg, self.taps, self.avg_n)
        lat = (bp[:, self.left] - bp[:, self.right]).flatten(1, 2).transpose(1, 2)
        h, _ = self.gru(self.lat(lat))
        return self.out(torch.cat([h, zf_full], -1))[..., 0]


class Encoder(nn.Module):
    """EEG (B, 62, T) at 128 Hz -> e(t) (B, T64, 64) and hazard logit h(t) (B, T64), both causal; side_aware adds
    the attended-ear logit (B, T64), > 0 = right ear."""

    def __init__(self, n_subjects, side_aware=False):
        super().__init__()
        self.adapter = SubjectAdapter(n_subjects, C.N_CH)
        self.time = ConvTime()
        self.gru_f = nn.GRU(C.K_CTRL, C.D_FAST, batch_first=True)
        self.head_e = nn.Sequential(nn.LayerNorm(C.D_FAST), nn.Linear(C.D_FAST, C.EEG_EMB))
        self.switch = nn.GRU(C.D_FAST, C.D_SLOW, batch_first=True)
        self.hazard = nn.Linear(C.D_SLOW, 1)
        self.ear = EarHead() if side_aware else None

    def forward(self, eeg, subj):
        zf, _ = self.gru_f(self.time(self.adapter(eeg, subj)))
        e_full = self.head_e(zf)
        haz = self.hazard(self.switch(zf)[0])[..., 0]
        out = dict(e_full=e_full, haz_full=haz, e=e_full[:, N0:], haz=haz[:, N0:])
        if self.ear is not None:                                # the ear head reads the un-adapted EEG (as NODE_V2)
            ear = self.ear(eeg, zf)
            out.update(ear_full=ear, ear=ear[:, N0:])
        return out


class SpeechTower(nn.Module):
    def __init__(self, n_feat=28):
        super().__init__()
        d = C.EEG_EMB
        self.inp = nn.Conv1d(n_feat, d, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(d, d, 3, padding=dl, dilation=dl), nn.GELU(), ChanNorm(d), nn.Dropout(0.1))
            for dl in (1, 2, 4))
        self.out = nn.Conv1d(d, d, 1)

    def forward(self, x):                                       # (N, F, T128) -> (N, D, T64)
        h = self.inp(F.avg_pool1d(x, 2))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


def windowed_pearson(a, b, win, hop):
    B, S, D, T = b.shape
    a = a.expand(B, S, D, T)

    def pool(x):
        return F.avg_pool1d(x.reshape(-1, 1, T), win, hop).view(B, S, D, -1)

    ma, mb = pool(a), pool(b)
    cov = pool(a * b) - ma * mb
    va = (pool(a * a) - ma * ma).clamp_min(1e-6)
    vb = (pool(b * b) - mb * mb).clamp_min(1e-6)
    return (cov / (va * vb).sqrt()).mean(2)


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.lags = list(range(0, C.MAX_LAG + 1, C.LAG_STEP))
        self.lag_logits = nn.Parameter(torch.zeros(len(self.lags)))
        self.log_scale = nn.Parameter(torch.tensor(math.log(C.SCALE_INIT)))

    def scale(self):
        return self.log_scale.exp().clamp(1.0, 100.0)

    def forward(self, e, sp, win, hop):                         # e (B, T, D); sp (B, S, D, T + MAX_LAG)
        T = e.shape[1]
        ea = e.transpose(1, 2).unsqueeze(1)
        w = torch.softmax(self.lag_logits, 0)
        out = 0
        for wi, lag in zip(w, self.lags):
            out = out + wi * windowed_pearson(ea, sp[..., C.MAX_LAG - lag:C.MAX_LAG - lag + T], win, hop)
        return out


class EEGEvidence(nn.Module):
    """NODE_V2's encoder, speech tower and matcher: the evidence of the switching module."""

    def __init__(self, n_subjects=18, side_aware=False):
        super().__init__()
        self.side_aware = side_aware
        self.enc = Encoder(n_subjects, side_aware)
        self.tower = SpeechTower()
        self.matcher = Matcher()

    def speech(self, sp):                                       # (B, S, 28, T128) -> (B, S, 64, T64)
        B, S, nf, T = sp.shape
        return self.tower(sp.reshape(B * S, nf, T)).view(B, S, C.EEG_EMB, -1)

    def evidence(self, eeg, subj, sp):
        """eeg (B, 62, T); sp (B, 2, 28, T - 2 s + 0.5 s) Mel of the two streams from 0.5 s before the scored part
        -> scores (B, 2, n_dec), margin (B, n_dec), hazard per decision (B, n_dec)."""
        enc = self.enc(eeg, subj)
        sc = self.matcher(enc["e"], self.speech(sp), WIN, HOP)
        idx = torch.arange(sc.shape[-1], device=eeg.device) * HOP + WIN - 1
        haz = enc["haz"][:, idx[:, None] - torch.arange(HOP, device=eeg.device)[None]].mean(-1)
        return sc, sc[:, 0] - sc[:, 1], haz

    def evidence_side(self, eeg, subj, sp):
        """As evidence() plus the ear logit per decision (mean over the last 0.25 s, > 0 = right ear)."""
        enc = self.enc(eeg, subj)
        sc = self.matcher(enc["e"], self.speech(sp), WIN, HOP)
        idx = torch.arange(sc.shape[-1], device=eeg.device) * HOP + WIN - 1
        last = idx[:, None] - torch.arange(HOP, device=eeg.device)[None]
        return sc, sc[:, 0] - sc[:, 1], enc["haz"][:, last].mean(-1), enc["ear"][:, last].mean(-1)

    def load_node_v2(self, path=None, run=None):
        """The trained NODE_V2 run's weights for these parts (strict for every parameter used here)."""
        path = path or C.NODE_CKPT / (run or C.NODE_RUN) / f"stage{C.NODE_STAGE}_best.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if (ck.get("time"), ck.get("switch")) != ("conv", "fs"):
            raise ValueError(f"{path}: this copy implements time 'conv' + switch 'fs', not {ck.get('time')} / "
                             f"{ck.get('switch')}")
        if (ck.get("side", "blind") == "aware") != self.side_aware:
            raise ValueError(f"{path}: side '{ck.get('side', 'blind')}' but this copy has side_aware={self.side_aware}")
        own = self.state_dict()
        sd = {k: v for k, v in ck["model"].items() if k in own}
        missing = sorted(set(own) - set(sd))
        if missing:
            raise KeyError(f"{path} lacks {missing[:5]}")
        self.load_state_dict(sd)
        return path


# ================================================================ data access and the decision grid
class EEGStore:
    """Memory-mapped EEG (cache/Encoder_NODE/eeg_S<n>.npy: band-passed, z-scored, Euclidean-aligned with training
    trials, (60 trials, 62, 7680)); subject indices in NODE_V2's order (S1..S18 -> 0..17, for the subject adapter)."""

    def __init__(self, listens):
        self.subjects = sorted({l["subject"] for l in listens}, key=lambda s: int(s[1:]))
        self.subj_idx = {s: i for i, s in enumerate(self.subjects)}
        self.eeg = {s: np.load(C.NODE_CACHE / f"eeg_{s}.npy", mmap_mode="r") for s in self.subjects}


def window_labels(lab, win, hop):
    p0 = F.avg_pool1d((lab == 0).float()[:, None], win, hop)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], win, hop)[:, 0]
    return (p1 > p0).long(), torch.maximum(p0, p1)


def decision_targets(lab, n_dec):
    """lab (B, T64) over the scored part -> fraction of the last 0.25 s attended to stream 0, valid (>= half labelled)."""
    p0 = F.avg_pool1d((lab == 0).float()[:, None], HOP, HOP)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], HOP, HOP)[:, 0]
    off = WIN // HOP - 1
    p0, p1 = p0[:, off:off + n_dec], p1[:, off:off + n_dec]
    known = p0 + p1
    return p0 / known.clamp_min(1e-6), known > 0.5


def decision_times():
    """Decision times (s) of a 60 s trial: end of the first 2 s window after the 2 s warm-up, then every 0.25 s."""
    n = (C.TRIAL_SAMPLES // 2 - N0 - WIN) // HOP + 1
    return (C.WARMUP_S + (np.arange(n) * HOP + WIN) / C.MODEL_FS).astype(np.float32)


if __name__ == "__main__":                                      # loads NODE_V2's weights, checks causality
    net = EEGEvidence()
    print(f"loaded {net.load_node_v2()}")
    net.eval()
    x = torch.randn(1, C.N_CH, 1024)
    y = x.clone()
    y[..., 600:] = torch.randn(1, C.N_CH, 424)
    with torch.no_grad():
        a, b = net.enc(x, torch.tensor([0])), net.enc(y, torch.tensor([0]))
    d = (a["e_full"] - b["e_full"]).abs().amax(-1)[0]
    print(f"causal: outputs before frame 300 unchanged by later EEG: {bool(d[:300].max() < 1e-5)}")
