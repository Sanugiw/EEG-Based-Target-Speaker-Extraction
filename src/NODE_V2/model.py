"""NODE_V2 model: causal EEG encoder (time branch + spectral branch), speech tower, matcher, tracker, fusion probe.

Shapes (B batch, T EEG samples at 128 Hz, T64 = T / 2 frames at 64 Hz, n0 = WARMUP_S * 64 warm-up frames):

    EEG (B, 62, T) -> subject adapter ->
      time branch  "attn":  per-electrode causal tokenizer -> + position encoding (REVE: xyz -> Fourier) + causal
                            conv over scalp neighbours (CBraMod ACPE) -> spatial attention across the 62 electrode
                            tokens of each frame (CBraMod's spatial half) -> 8 learned pooling queries
                   "attn_nopos": the same without both position terms
                   "conv":  Encoder_NODE's front-end (62 -> 32 spatial filters, causal multi-resolution convs)
                   -> fast GRU -> e(t) (B, T64, 64)                 the K, V of a future fusion module
    EEG (B, 62, T) (un-adapted) ->
      switch branch "spec": causal band power -> lateralization L = left - right (odd under a hemisphere swap)
                            and symmetric power S (even) -> only mirror-invariant features (u(t) u(t-lag),
                            |u(t) - u(t-lag)| with u = W L, and S changes) -> slow GRU -> slow state
                    "fs":   Encoder_NODE's slow GRU on the fast state
      -> hazard h(t) (B, T64): switch logit from the EEG alone (what fusion can use; no talker streams needed)

    tracker: decision every 0.25 s from the 2 s matching margin m = score(stream 0) - score(stream 1) + slow state
    fusion probe: mono-mixture log-Mel frames (Q) attend to the last 2 s of e(t) (K, V), temperature from h(t)
                  -> attended talker's log-Mel. A stand-in for the planned TSE fusion, to test that e(t) is usable.

Every module is causal: an output at frame t never reads EEG or audio after t (checked by python model.py).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import firwin

if __package__:
    from . import config as C
else:
    import config as C


def cpad(x, n):
    return F.pad(x, (n, 0))


# ================================================================ shared pieces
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
    """SAASDNet's gated multi-resolution block, causal (as in Encoder_NODE)."""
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


def electrode_geometry():
    """positions (62, 3) scaled to unit radius, kNN table (62, k) including the electrode itself."""
    pos = np.load(C.POSITIONS).astype(np.float64)
    if pos.shape != (C.N_CH, 3):
        raise ValueError(f"{C.POSITIONS}: {pos.shape}")
    mirrored = pos[C.MIRROR_PERM] * np.array([-1.0, 1.0, 1.0])
    if np.abs(mirrored - pos).max() > 5e-3:                     # REVE's bank is symmetric to ~4 mm
        raise ValueError("electrode positions are not mirror-symmetric in x")
    pos = (pos + mirrored) / 2                                  # exactly symmetric (as src/lateral_gat/montage.py)
    pos = pos / np.linalg.norm(pos, axis=1).max()
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return pos.astype(np.float32), np.argsort(d, axis=1)


# ================================================================ time branch
class ConvTime(nn.Module):
    """Baseline = Encoder_NODE's front-end: spatial filters 62 -> 32, causal multi-res convs, 128 -> 64 Hz."""

    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv1d(C.N_CH, C.N_VIRTUAL, 1)
        self.mr = MultiResCausal(C.N_VIRTUAL, C.D_FEAT)
        self.down = nn.Conv1d(C.D_FEAT, C.D_FEAT, 2, stride=2)
        self.norm = ChanNorm(C.D_FEAT)
        self.drop = nn.Dropout(C.DROPOUT)
        self.ctrl = nn.Sequential(nn.Linear(C.D_FEAT, C.K_CTRL), nn.LayerNorm(C.K_CTRL))

    def forward(self, x):                                       # (B, 62, T) -> (B, T64, K_CTRL)
        h = self.drop(self.norm(self.down(F.gelu(self.mr(self.spatial(x))))))
        return self.ctrl(h.transpose(1, 2))


class AttnTime(nn.Module):
    """Electrode tokens + (optional) position encoding + spatial attention per 64 Hz frame + attention pooling."""

    def __init__(self, use_pos=True):
        super().__init__()
        D, self.use_pos = C.D_TOK, use_pos
        self.tok_in = nn.Conv1d(1, D, 7)
        self.tok_mr = MultiResCausal(D, D)
        self.tok_down = nn.Conv1d(D, D, 2, stride=2)
        if use_pos:
            pos, knn = electrode_geometry()
            freqs = 2.0 ** torch.arange(C.N_FOURIER)
            ang = torch.from_numpy(pos)[:, :, None] * freqs * math.pi                   # (62, 3, NF)
            self.register_buffer("fourier", torch.cat([ang.sin(), ang.cos()], -1).flatten(1))
            self.pos_lin = nn.Linear(self.fourier.shape[1], D)
            adj = torch.zeros(C.N_CH, C.N_CH)
            adj.scatter_(1, torch.from_numpy(knn[:, :C.KNN + 1]), 1.0)
            self.register_buffer("adj", adj / adj.sum(1, keepdim=True))
            self.pe_conv = nn.Conv1d(D, D, C.PE_KERNEL, groups=D)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ffn = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.pool_q = nn.Parameter(torch.randn(C.N_POOL, D) / math.sqrt(D))
        self.pool_kv = nn.Linear(D, 2 * D)
        self.out = nn.Sequential(nn.Linear(C.N_POOL * D, C.K_CTRL), nn.LayerNorm(C.K_CTRL))
        self.drop = nn.Dropout(C.DROPOUT)

    def forward(self, x):                                       # (B, 62, T) -> (B, T64, K_CTRL)
        B, E, T = x.shape
        D, H = C.D_TOK, C.N_HEADS
        h = F.gelu(self.tok_in(cpad(x.reshape(B * E, 1, T), 6)))
        h = self.tok_down(F.gelu(self.tok_mr(h)))               # (B*E, D, T64), shared over electrodes
        T64 = h.shape[-1]
        h = h.view(B, E, D, T64)
        if self.use_pos:
            h = h + self.pos_lin(self.fourier)[None, :, :, None]
            nb = torch.einsum("ij,bjdt->bidt", self.adj, h).reshape(B * E, D, T64)
            h = h + self.pe_conv(cpad(nb, C.PE_KERNEL - 1)).view(B, E, D, T64)
        tok = h.permute(0, 3, 1, 2).reshape(B * T64, E, D)    # one sequence of 62 tokens per frame
        q, k, v = self.qkv(self.norm1(tok)).view(-1, E, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, E, D)
        tok = tok + self.drop(self.proj(a))
        tok = tok + self.drop(self.ffn(self.norm2(tok)))
        kp, vp = self.pool_kv(self.norm3(tok)).chunk(2, -1)
        att = torch.softmax(torch.einsum("qd,ned->nqe", self.pool_q, kp) / math.sqrt(D), -1)
        pooled = torch.einsum("nqe,ned->nqd", att, vp).reshape(B, T64, C.N_POOL * D)
        return self.drop(self.out(pooled))


# ================================================================ spectral (switch) branch
def fir_taps():
    taps = np.stack([firwin(C.BP_TAPS, [lo, hi], pass_zero=False, fs=C.EEG_FS) for lo, hi in C.BP_BANDS])
    return torch.tensor(taps, dtype=torch.float32)[:, None]


@torch.no_grad()
def band_power(x, taps, avg_n):
    """(B, 62, T) at 128 Hz -> causal log band power (B, 62, nb, T64); frame j ends at sample 2j + 1."""
    B, E, T = x.shape
    y = F.conv1d(cpad(x.reshape(B * E, 1, T), C.BP_TAPS - 1), taps)
    p = F.avg_pool1d(cpad(y * y, avg_n - 1), avg_n, stride=1)[..., 1::2]
    return torch.log(p + 1e-4).view(B, E, len(C.BP_BANDS), -1)


class EarHead(nn.Module):
    """Side-AWARE attended-ear head (--side aware): signed lateralization L = left - right band power over the
    27 mirrored pairs (changes sign under a hemisphere swap, so it can say "left" or "right"), a small causal GRU,
    concatenated with the fast state. Output: logit per frame, > 0 = right ear / stream 1."""

    def __init__(self):
        super().__init__()
        self.register_buffer("taps", fir_taps())
        self.register_buffer("left", torch.tensor(C.LEFT_IDX))
        self.register_buffer("right", torch.tensor(C.RIGHT_IDX))
        self.avg_n = int(C.BP_AVG_S * C.EEG_FS)
        n = len(C.LEFT_IDX) * len(C.BP_BANDS)
        self.lat = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 32), nn.GELU(), nn.Dropout(C.DROPOUT))
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(32 + C.D_FAST), nn.Linear(32 + C.D_FAST, 1))

    def lateralization(self, eeg):
        bp = band_power(eeg, self.taps, self.avg_n)
        return (bp[:, self.left] - bp[:, self.right]).flatten(1, 2).transpose(1, 2)

    def readout(self, lat, zf_full):
        h, _ = self.gru(self.lat(lat))
        return self.out(torch.cat([h, zf_full], -1))[..., 0]

    def forward(self, eeg, zf_full):
        return self.readout(self.lateralization(eeg), zf_full)


class SpectralBranch(nn.Module):
    """Causal band power -> mirror-invariant lateralization-change features -> slow GRU. Exactly invariant to a
    hemisphere swap of the input, so it cannot learn "left" or "right", only "something changed"."""

    def __init__(self):
        super().__init__()
        self.register_buffer("taps", fir_taps())
        for name, idx in (("left", C.LEFT_IDX), ("right", C.RIGHT_IDX), ("mid", C.MID_IDX)):
            self.register_buffer(name, torch.tensor(idx))
        nb = len(C.BP_BANDS)
        self.avg_n = int(C.BP_AVG_S * C.EEG_FS)
        self.lags = [int(s * C.MODEL_FS) for s in C.SPEC_LAGS_S]
        self.w_lat = nn.Linear(len(C.LEFT_IDX) * nb, C.D_SPEC, bias=False)     # no bias: u stays odd
        self.w_sym = nn.Linear((len(C.LEFT_IDX) + len(C.MID_IDX)) * nb, C.D_SPEC)
        n_feat = C.D_SPEC * (1 + 3 * len(self.lags))
        self.inp = nn.Sequential(nn.LayerNorm(n_feat), nn.Linear(n_feat, 64), nn.GELU(), nn.Dropout(C.DROPOUT))
        self.gru = nn.GRU(64, C.D_SLOW, batch_first=True)

    def band_power(self, x):
        return band_power(x, self.taps, self.avg_n)

    def forward(self, x):
        bp = self.band_power(x)
        lat = (bp[:, self.left] - bp[:, self.right]).flatten(1, 2).transpose(1, 2)       # (B, T64, 108), odd
        sym = torch.cat([bp[:, self.left] + bp[:, self.right], bp[:, self.mid]], 1).flatten(1, 2).transpose(1, 2)
        u, v = self.w_lat(lat), self.w_sym(sym)
        T64 = u.shape[1]
        feats = [v]
        for lag in self.lags:
            idx = (torch.arange(T64, device=u.device) - lag).clamp_min(0)
            ul, vl = u[:, idx], v[:, idx]
            feats += [u * ul, (u - ul).abs(), v - vl]
        s, _ = self.gru(self.inp(torch.cat(feats, -1)))
        return s


# ================================================================ encoder
class Encoder(nn.Module):
    def __init__(self, n_subjects, time="attn", switch="spec", side="blind"):
        super().__init__()
        self.time_kind, self.switch_kind, self.n0 = time, switch, int(C.WARMUP_S * C.MODEL_FS)
        self.adapter = SubjectAdapter(n_subjects, C.N_CH) if C.SUBJECT_ADAPTER else None
        self.time = ConvTime() if time == "conv" else AttnTime(use_pos=time == "attn")
        self.gru_f = nn.GRU(C.K_CTRL, C.D_FAST, batch_first=True)
        self.head_e = nn.Sequential(nn.LayerNorm(C.D_FAST), nn.Linear(C.D_FAST, C.EMB_DIM))
        self.switch = SpectralBranch() if switch == "spec" else nn.GRU(C.D_FAST, C.D_SLOW, batch_first=True)
        self.hazard = nn.Linear(C.D_SLOW, 1)
        self.ear = EarHead() if side == "aware" else None

    def forward(self, eeg, subj):
        x = self.adapter(eeg, subj) if self.adapter is not None else eeg
        zf, _ = self.gru_f(self.time(x))                        # (B, T64, D_FAST) over the whole crop
        e_full = self.head_e(zf)
        slow = self.switch(eeg) if self.switch_kind == "spec" else self.switch(zf)[0]   # spec: un-adapted EEG
        haz = self.hazard(slow)[..., 0]
        n0 = self.n0
        ear = self.ear(eeg, zf)[:, n0:] if self.ear is not None else None
        return dict(e_full=e_full, haz_full=haz, e=e_full[:, n0:], zf=zf[:, n0:], slow=slow[:, n0:], haz=haz[:, n0:],
                    ear=ear)


# ================================================================ speech side, matcher, tracker (as Encoder_NODE)
class SpeechTower(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        d = C.EMB_DIM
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


class Tracker(nn.Module):
    """du/dt = -kappa (u - alpha m), g = sigmoid(u / tau); kappa, tau from the slow state, |m| and |dm|."""

    def __init__(self, side_aware=False):
        super().__init__()
        n_in = C.D_SLOW + 2 + int(side_aware)
        self.kappa = nn.Linear(n_in, 1)
        self.sw = nn.Sequential(nn.Linear(n_in, 32), nn.GELU(), nn.Linear(32, 1))
        self.alpha = nn.Parameter(torch.tensor(C.MARGIN_SCALE_INIT))
        self.log_tau0 = nn.Parameter(torch.tensor(math.log(C.TAU0)))
        self.tau_gain = nn.Parameter(torch.zeros(1))
        if side_aware:                              # evidence = alpha * margin - beta * ear logit (ear > 0 = stream 1)
            self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, margin, slow, ear=None):
        dm = F.pad((margin[:, 1:] - margin[:, :-1]).abs(), (1, 0))
        parts = [slow, margin.abs().unsqueeze(-1), dm.unsqueeze(-1)]
        evidence = self.alpha * margin
        if ear is not None:
            parts.append(ear.abs().unsqueeze(-1))
            evidence = evidence - self.beta * ear
        feats = torch.cat(parts, -1)
        kappa = C.KAPPA_MIN + (C.KAPPA_MAX - C.KAPPA_MIN) * torch.sigmoid(self.kappa(feats)[..., 0])
        p_sw = torch.sigmoid(self.sw(feats)[..., 0])
        step = 1 - torch.exp(-kappa * C.DEC_HOP_S)
        u, us = margin.new_zeros(margin.shape[0]), []
        for n in range(margin.shape[1]):
            u = u + step[:, n] * (evidence[:, n] - u)
            us.append(u)
        u = torch.stack(us, 1)
        tau = self.log_tau0.exp() * (1 + F.softplus(self.tau_gain) * p_sw)
        return dict(g=torch.sigmoid(u / tau), u=u, p_sw=p_sw, kappa=kappa)


# ================================================================ fusion probe (single-channel mixture + EEG)
def banded_attention(q, k, v, win, null_k, null_v, heads, block=256):
    """Causal cross-attention: query frame t sees key frames (t - win, t] plus a learned null key. (B, T, D)."""
    B, T, D = q.shape
    dh, out = D // heads, []
    for s in range(0, T, block):
        e = min(T, s + block)
        ks = max(0, s - win + 1)
        tq = torch.arange(s, e, device=q.device)[:, None]
        tk = torch.arange(ks, e, device=q.device)[None, :]
        allowed = (tk <= tq) & (tk > tq - win)
        allowed = torch.cat([allowed.new_ones(e - s, 1), allowed], 1)
        kb = torch.cat([null_k.expand(B, 1, D), k[:, ks:e]], 1)
        vb = torch.cat([null_v.expand(B, 1, D), v[:, ks:e]], 1)

        def split(x):
            return x.view(B, -1, heads, dh).transpose(1, 2)

        o = F.scaled_dot_product_attention(split(q[:, s:e]), split(kb), split(vb), attn_mask=allowed)
        out.append(o.transpose(1, 2).reshape(B, e - s, D))
    return torch.cat(out, 1)


class FusionProbe(nn.Module):
    """Q: mono-mixture log-Mel frames (causal convs). K, V: e(t) of the last FUSE_WIN_S. Attention temperature
    grows with the hazard (softer near a likely switch). Output: the attended talker's log-Mel (residual on the
    mixture). use_eeg=False drops the attention: the no-EEG baseline that shows the priors (louder side, gender)."""

    def __init__(self, use_eeg=True):
        super().__init__()
        D, self.use_eeg = C.D_FUSE, use_eeg
        self.q_in = nn.Conv1d(C.N_MEL, D, 5)
        self.q_ctx = nn.Conv1d(D, D, 5, dilation=2)
        self.q_norm = nn.LayerNorm(D)
        self.q_proj = nn.Linear(D, D)
        self.kv = nn.Linear(C.EMB_DIM, 2 * D)
        self.null_kv = nn.Parameter(torch.zeros(2 * D))
        self.tau_gain = nn.Parameter(torch.zeros(1))
        self.o_proj = nn.Linear(D, D)
        self.gru = nn.GRU(D, D, batch_first=True)
        self.out = nn.Linear(D, C.N_MEL)

    def forward(self, mix, e_full, haz_full):                   # mix (B, N_MEL, T); e_full (B, T, EMB); haz (B, T)
        q = F.gelu(self.q_in(cpad(mix, 4)))
        q = (q + F.gelu(self.q_ctx(cpad(q, 8)))).transpose(1, 2)
        z = q
        if self.use_eeg:
            k, v = self.kv(e_full).chunk(2, -1)
            nk, nv = self.null_kv.chunk(2)
            tau = 1 + F.softplus(self.tau_gain) * torch.sigmoid(haz_full)
            a = banded_attention(self.q_proj(self.q_norm(q)) / tau[..., None], k, v, int(C.FUSE_WIN_S * C.MODEL_FS),
                                 nk, nv, C.FUSE_HEADS)
            z = q + self.o_proj(a)
        y, _ = self.gru(z)
        return mix + self.out(y).transpose(1, 2)


def probe_targets(aud, lab, n0):
    """aud (B, 3, M, T) over the crop, lab (B, T - n0) -> attended / unattended log-Mel over the scored part."""
    s0, s1 = aud[:, 1, :, n0:], aud[:, 2, :, n0:]
    att = torch.where(lab[:, None] == 1, s1, s0)
    un = torch.where(lab[:, None] == 1, s0, s1)
    return att, un


# ================================================================ system
class System(nn.Module):
    def __init__(self, n_subjects, n_feat, time="attn", switch="spec", probe_eeg=True, side="blind"):
        super().__init__()
        self.enc = Encoder(n_subjects, time, switch, side)
        self.tower = SpeechTower(n_feat)
        self.matcher = Matcher()
        self.tracker = Tracker(side_aware=side == "aware")
        self.forecast = nn.Linear(C.D_FAST, C.N_CH * C.FORECAST_H)
        self.probe = FusionProbe(use_eeg=probe_eeg)

    def speech(self, sp):
        B, S, nf, T = sp.shape
        return self.tower(sp.reshape(B * S, nf, T)).view(B, S, C.EMB_DIM, -1)

    def forecast_loss(self, out, eeg):
        """From z_f at frame n0 + j predict the next FORECAST_H frames of the (unmasked) 64 Hz EEG."""
        H, n0 = C.FORECAST_H, self.enc.n0
        target = F.avg_pool1d(eeg, 2)[:, :, n0 + 1:].unfold(-1, H, 1).permute(0, 2, 1, 3)
        zf = out["zf"][:, :target.shape[1]]
        pred = self.forecast(zf).view(*zf.shape[:2], C.N_CH, H)
        return ((pred - target) ** 2).mean(dim=(1, 2, 3))

    def decisions(self, e, sp_emb, slow, ear=None):
        win, hop = int(C.DEC_WIN_S * C.MODEL_FS), int(C.DEC_HOP_S * C.MODEL_FS)
        sc = self.matcher(e, sp_emb, win, hop)
        margin = sc[:, 0] - sc[:, 1]
        idx = torch.arange(sc.shape[-1], device=e.device) * hop + win - 1
        ear_dec = F.avg_pool1d(ear[:, None], win, hop)[:, 0] if ear is not None else None   # same 2 s windows
        return sc, margin, idx, self.tracker(margin, slow[:, idx], ear_dec)


def ear_loss(ear, lab):
    """BCE of the ear logit against the attended ear (1 = right), frames with a known label."""
    known = lab >= 0
    if not known.any():
        return ear.sum() * 0, float("nan")
    y = (lab[known] == 1).float()
    return F.binary_cross_entropy_with_logits(ear[known], y), ((ear[known] > 0).float() == y).float().mean().item()


# ================================================================ labels and losses
def window_labels(lab, win, hop):
    p0 = F.avg_pool1d((lab == 0).float()[:, None], win, hop)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], win, hop)[:, 0]
    return (p1 > p0).long(), torch.maximum(p0, p1)


def match_loss(sc_pos, sc_neg, lab, win, hop, scale):
    """InfoNCE per window: attended talker vs unattended (same time) + both talkers >= 4 s away."""
    wl, pur = window_labels(lab, win, hop)
    valid = pur >= C.MIN_PURITY
    att = sc_pos.gather(1, wl[:, None])[:, 0]
    un = sc_pos.gather(1, (1 - wl)[:, None])[:, 0]
    if not valid.any():
        return sc_pos.sum() * 0, float("nan")
    logits = torch.stack([att, un, sc_neg[:, 0], sc_neg[:, 1]], -1)[valid] * scale
    loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))
    return loss, (att > un)[valid].float().mean().item()


def switch_triangles(lab):
    sw = ((lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)).float()
    sw = F.pad(sw, (1, 0))
    R = int(C.SWITCH_R_S * C.MODEL_FS)
    kernel = (1 - torch.arange(-R, R + 1, device=lab.device).abs() / R).clamp_min(0).float()
    return F.conv1d(sw[:, None], kernel.view(1, 1, -1), padding=R)[:, 0].clamp(max=1)


def decision_targets(lab, n_dec):
    win, hop = int(C.DEC_WIN_S * C.MODEL_FS), int(C.DEC_HOP_S * C.MODEL_FS)
    p0 = F.avg_pool1d((lab == 0).float()[:, None], hop, hop)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], hop, hop)[:, 0]
    off = win // hop - 1
    p0, p1 = p0[:, off:off + n_dec], p1[:, off:off + n_dec]
    known = p0 + p1
    target, valid = p0 / known.clamp_min(1e-6), known > 0.5
    idx = torch.arange(n_dec, device=lab.device) * hop + win - 1
    return target, valid, switch_triangles(lab)[:, idx], idx


def track_loss(tr, haz, target, valid, sw):
    g = tr["g"].clamp(1e-4, 1 - 1e-4)
    l_g = F.binary_cross_entropy(g[valid], target[valid]) if valid.any() else g.sum() * 0
    l_sw = F.binary_cross_entropy(tr["p_sw"].clamp(1e-4, 1 - 1e-4), sw)
    l_h = F.binary_cross_entropy_with_logits(haz, sw)
    l_sm = ((1 - C.SMOOTH_BETA * tr["p_sw"][:, 1:]) * (g[:, 1:] - g[:, :-1]).abs()).mean()
    acc = ((g > 0.5) == (target > 0.5))[valid].float().mean().item() if valid.any() else float("nan")
    loss = l_g + C.LAMBDA_SW * l_sw + C.LAMBDA_HAZ * l_h + C.LAMBDA_SMOOTH * l_sm
    return loss, dict(gate=l_g.item(), switch=l_sw.item(), hazard=l_h.item(), gate_acc=acc)


# ================================================================ self-test: causality, mirror invariance, stream swap
if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, cut = 2, 6 * C.EEG_FS, 4 * C.EEG_FS
    eeg, subj = torch.randn(B, C.N_CH, T), torch.zeros(B, dtype=torch.long)
    for time, switch, side in (("attn", "spec", "blind"), ("attn_nopos", "fs", "blind"), ("conv", "spec", "blind"),
                               ("conv", "fs", "aware")):
        sysm = System(18, 28, time, switch, side=side).eval()
        n_enc = sum(p.numel() for p in sysm.enc.parameters())
        with torch.no_grad():
            a = sysm.enc(eeg, subj)
            fut = eeg.clone(); fut[..., cut:] = torch.randn_like(fut[..., cut:])
            b = sysm.enc(fut, subj)
            j = cut // 2                                        # frames < j depend only on samples < cut
            d_e = (a["e_full"][:, :j] - b["e_full"][:, :j]).abs().max().item()
            d_h = (a["haz_full"][:, :j] - b["haz_full"][:, :j]).abs().max().item()
            d_after = (a["e_full"][:, j + 2:] - b["e_full"][:, j + 2:]).abs().max().item()
            mir = sysm.enc(eeg[:, C.MIRROR_PERM], subj)
            d_mir = (mir["haz_full"] - a["haz_full"]).abs().max().item()
            mix = torch.randn(B, C.N_MEL, T // 2)
            p1 = sysm.probe(mix, a["e_full"], a["haz_full"])
            mix2 = mix.clone(); mix2[..., j:] = torch.randn_like(mix2[..., j:])
            e2 = a["e_full"].clone(); e2[:, j:] = torch.randn_like(e2[:, j:])
            p2 = sysm.probe(mix2, e2, a["haz_full"])
            d_probe = (p1[..., :j] - p2[..., :j]).abs().max().item()
            if side == "aware":                         # ear head: causal, and it must NOT be mirror-invariant
                jn = j - sysm.enc.n0
                d_ear = (a["ear"][:, :jn] - b["ear"][:, :jn]).abs().max().item()
                d_ear_mir = (mir["ear"] - a["ear"]).abs().max().item()
                print(f"  ear head: causal {d_ear:.1e}, change under mirror {d_ear_mir:.1e}")
                assert d_ear < 1e-5 and d_ear_mir > 1e-4
        print(f"{time:10s} + {switch:4s} ({side}): encoder {n_enc:,} params | causal e {d_e:.1e} hazard {d_h:.1e} "
              f"(after cut {d_after:.1e}) | probe causal {d_probe:.1e} | hazard mirror change {d_mir:.1e}")
        assert d_e < 1e-5 and d_h < 1e-5 and d_probe < 1e-5 and d_after > 1e-3
        if switch == "spec":
            assert d_mir < 1e-4, "spectral branch must be invariant to a hemisphere swap"
    m = torch.randn(B, 40)
    tr = Tracker().eval()
    s = torch.randn(B, 40, C.D_SLOW)
    g1, g2 = tr(m, s)["g"], tr(-m, s)["g"]
    print(f"stream swap: max |g(-m) - (1 - g(m))| = {(g2 - (1 - g1)).abs().max().item():.1e}")
    print("self-test passed")
