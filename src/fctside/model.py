"""Side-aware FCTNet-style encoder + NODE_V2's speech tower and matcher, causal, on NODE_V2's 64 Hz grid.

    trunk     (FCTNet, Ding et al. IEEE TBME 2025, made causal and time-resolved)
              subject adapter (62 x 62, identity init) -> causal FIR sub-bands (4) ->
              FA  x_f = sum_b sigmoid(w_b) x_b                       one learned weight per sub-band
              CA  v(t) = variance over the last 1 s per channel, z-scored over channels -> MLP -> sigmoid -> x_c = w(t) x_f
              TA  3 causal temporal convs (kernel 17; 62 -> 2d -> 4d -> d; the second at stride 2: 128 -> 64 Hz)
                  -> causal self-attention over the last 2 s (pre-LN, as src/sgad's FCTNet deviation) + residual
              no hemisphere mirroring anywhere: side-aware
    heads     e(t) = LN + Linear (64-d, compared with speech by the matcher)
              ear(t): NODE_V2's EarHead (signed left - right band-power lateralization + small GRU, with the trunk state)
              h(t): slow GRU on the (detached) trunk state -> switch hazard logit
    speech    NODE_V2's speech tower (28-band Mel -> 64-d at 64 Hz) and matcher (Pearson over a window, learned weights
              over 0-0.5 s of EEG lag): time-resolved, so it can score the generator output vs the remainder every 0.25 s
Unlike src/sgad's FCTNet: causal (streaming), a time-resolved e(t) instead of one mean vector per 1 s window,
4 sub-bands (the EEG cache is 0.5-32 Hz), extra ear and hazard heads.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import firwin

import config as C

WIN = int(C.DEC_WIN_S * C.MODEL_FS)                             # 128 frames: the 2 s matching window
HOP = int(C.DEC_HOP_S * C.MODEL_FS)                             # 16 frames: a decision every 0.25 s
N0 = int(C.WARMUP_S * C.MODEL_FS)                               # 128 warm-up frames that are never scored


def cpad(x, n):
    return F.pad(x, (n, 0))


def fir_bank(bands):
    taps = np.stack([firwin(C.FIR_TAPS, [lo, hi], pass_zero=False, fs=C.EEG_FS) for lo, hi in bands])
    return torch.tensor(taps, dtype=torch.float32)[:, None]     # (nb, 1, K)


def subbands(x, taps):
    """(B, E, T) -> causal band-passed (B, nb, E, T)."""
    B, E, T = x.shape
    y = F.conv1d(cpad(x.reshape(B * E, 1, T), taps.shape[-1] - 1), taps)
    return y.view(B, E, -1, T).transpose(1, 2)


def band_power(x, taps, avg_n):
    """(B, 62, T) at 128 Hz -> causal log band power (B, 62, nb, T64); frame j ends at sample 2j + 1."""
    B, E, T = x.shape
    y = F.conv1d(cpad(x.reshape(B * E, 1, T), taps.shape[-1] - 1), taps)
    p = F.avg_pool1d(cpad(y * y, avg_n - 1), avg_n, stride=1)[..., 1::2]
    return torch.log(p + 1e-4).view(B, E, taps.shape[0], -1)


class SubjectAdapter(nn.Module):
    def __init__(self, n_subjects, n_ch):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(n_ch).repeat(n_subjects, 1, 1))

    def forward(self, x, subj):
        return torch.bmm(self.weight[subj], x)


class FCTTrunk(nn.Module):
    """(B, 62, T128) -> trunk state (B, T64, D_MODEL), causal."""

    def __init__(self, n_subjects):
        super().__init__()
        d, k = C.D_MODEL, C.KERNEL
        self.adapter = SubjectAdapter(n_subjects, C.N_CH)
        self.register_buffer("taps", fir_bank(C.SUB_BANDS))
        self.w_f = nn.Parameter(torch.zeros(len(C.SUB_BANDS)))                 # FA (all bands 0.5 at init)
        self.ca = nn.Sequential(nn.Linear(C.N_CH, C.N_CH // 4), nn.ReLU(), nn.Linear(C.N_CH // 4, C.N_CH), nn.Sigmoid())
        self.ca_n = int(C.CA_WIN_S * C.EEG_FS)
        self.conv1 = nn.Conv1d(C.N_CH, 2 * d, k)
        self.conv2 = nn.Conv1d(2 * d, 4 * d, k, stride=2)
        self.conv3 = nn.Conv1d(4 * d, d, k)
        self.drop = nn.Dropout(C.TA_DROPOUT)
        self.attn = nn.MultiheadAttention(d, C.HEADS, batch_first=True)
        self.ln_in, self.ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn_n = int(C.ATTN_WIN_S * C.MODEL_FS)

    def forward(self, eeg, subj):
        k = C.KERNEL
        xb = subbands(self.adapter(eeg, subj), self.taps)
        xf = (torch.sigmoid(self.w_f)[None, :, None, None] * xb).sum(1)       # FA  (B, E, T)
        m = F.avg_pool1d(cpad(xf, self.ca_n - 1), self.ca_n, 1)
        v = (F.avg_pool1d(cpad(xf * xf, self.ca_n - 1), self.ca_n, 1) - m * m).clamp_min(0)
        v = (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-6)
        xc = self.ca(v.transpose(1, 2)).transpose(1, 2) * xf                  # CA  (B, E, T)
        h = self.drop(F.relu(self.conv1(cpad(xc, k - 1))))
        h = self.drop(F.relu(self.conv2(cpad(h, k - 2))))                     # frame j sees samples <= 2j + 1
        x3 = self.drop(F.relu(self.conv3(cpad(h, k - 1)))).transpose(1, 2)    # (B, T64, d)
        i = torch.arange(x3.shape[1], device=x3.device)
        blocked = (i[None, :] > i[:, None]) | (i[None, :] <= i[:, None] - self.attn_n)
        q = self.ln_in(x3)
        return self.ln(self.attn(q, q, q, attn_mask=blocked, need_weights=False)[0]) + x3


class EarHead(nn.Module):
    """NODE_V2's side-aware ear head: signed left - right band power over the 27 mirrored pairs, a small causal GRU,
    concatenated with the trunk state. Logit per 64 Hz frame, > 0 = right ear."""

    def __init__(self):
        super().__init__()
        self.register_buffer("taps", fir_bank(C.BP_BANDS))
        self.register_buffer("left", torch.tensor(C.LEFT_IDX))
        self.register_buffer("right", torch.tensor(C.RIGHT_IDX))
        self.avg_n = int(C.BP_AVG_S * C.EEG_FS)
        n = len(C.LEFT_IDX) * len(C.BP_BANDS)
        self.lat = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 32), nn.GELU(), nn.Dropout(C.EAR_DROPOUT))
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(32 + C.D_MODEL), nn.Linear(32 + C.D_MODEL, 1))

    def forward(self, eeg, z):
        bp = band_power(eeg, self.taps, self.avg_n)
        lat = (bp[:, self.left] - bp[:, self.right]).flatten(1, 2).transpose(1, 2)
        h, _ = self.gru(self.lat(lat))
        return self.out(torch.cat([h, z], -1))[..., 0]


class Encoder(nn.Module):
    def __init__(self, n_subjects):
        super().__init__()
        d = C.D_MODEL
        self.trunk = FCTTrunk(n_subjects)
        self.head_e = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.slow = nn.GRU(d, C.D_SLOW, batch_first=True)
        self.hazard = nn.Linear(C.D_SLOW, 1)
        self.ear = EarHead()

    def forward(self, eeg, subj):
        z = self.trunk(eeg, subj)
        e = self.head_e(z)
        haz = self.hazard(self.slow(z.detach())[0])[..., 0]     # the hazard does not shape the trunk
        ear = self.ear(eeg, z)                                   # the ear head reads the un-adapted EEG (as NODE_V2)
        return dict(e_full=e, haz_full=haz, ear_full=ear, e=e[:, N0:], haz=haz[:, N0:], ear=ear[:, N0:])


class SpeechTower(nn.Module):
    def __init__(self, n_feat=C.N_MEL):
        super().__init__()
        d = C.D_MODEL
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


class ChanNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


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


class FCTSide(nn.Module):
    def __init__(self, n_subjects=18):
        super().__init__()
        self.enc = Encoder(n_subjects)
        self.tower = SpeechTower()
        self.matcher = Matcher()

    def speech(self, sp):                                       # (B, S, 28, T128) -> (B, S, 64, T64)
        B, S, nf, T = sp.shape
        return self.tower(sp.reshape(B * S, nf, T)).view(B, S, C.D_MODEL, -1)

    def evidence(self, eeg, subj, sp):
        """Whole trials -> scores (B, 2, n_dec), margin stream 0 - stream 1 (B, n_dec), hazard and ear logit per
        decision (mean over the last 0.25 s), on switch_tse's decision grid."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=eeg.is_cuda):
            enc = self.enc(eeg, subj)
        e = enc["e"].float()
        sc = self.matcher(e, self.speech(sp).float(), WIN, HOP)
        idx = torch.arange(sc.shape[-1], device=eeg.device) * HOP + WIN - 1
        last = idx[:, None] - torch.arange(HOP, device=eeg.device)[None]
        return sc, sc[:, 0] - sc[:, 1], enc["haz"].float()[:, last].mean(-1), enc["ear"].float()[:, last].mean(-1)


# ================================================================ labels and losses (as NODE_V2)
def window_labels(lab, win, hop):
    p0 = F.avg_pool1d((lab == 0).float()[:, None], win, hop)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], win, hop)[:, 0]
    return (p1 > p0).long(), torch.maximum(p0, p1)


def match_loss(sc_pos, sc_neg, lab, win, hop, scale):
    """InfoNCE per window: attended talker vs unattended (same time) + both talkers >= 4 s away."""
    wl, pur = window_labels(lab, win, hop)
    valid = pur >= C.MIN_PURITY
    if not valid.any():
        return sc_pos.sum() * 0, float("nan")
    att = sc_pos.gather(1, wl[:, None])[:, 0]
    un = sc_pos.gather(1, (1 - wl)[:, None])[:, 0]
    logits = torch.stack([att, un, sc_neg[:, 0], sc_neg[:, 1]], -1)[valid] * scale
    loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))
    return loss, (att > un)[valid].float().mean().item()


def ear_loss(ear, lab):
    known = lab >= 0
    if not known.any():
        return ear.sum() * 0, float("nan")
    y = (lab[known] == 1).float()
    return F.binary_cross_entropy_with_logits(ear[known], y), ((ear[known] > 0).float() == y).float().mean().item()


def switch_triangles(lab):
    sw = ((lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)).float()
    sw = F.pad(sw, (1, 0))
    R = int(C.SWITCH_R_S * C.MODEL_FS)
    kernel = (1 - torch.arange(-R, R + 1, device=lab.device).abs() / R).clamp_min(0).float()
    return F.conv1d(sw[:, None], kernel.view(1, 1, -1), padding=R)[:, 0].clamp(max=1)


def decision_targets(lab, n_dec):
    """lab (B, T64) over the scored part -> fraction of the last 0.25 s attended to stream 0, valid (>= half labelled)."""
    p0 = F.avg_pool1d((lab == 0).float()[:, None], HOP, HOP)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], HOP, HOP)[:, 0]
    off = WIN // HOP - 1
    p0, p1 = p0[:, off:off + n_dec], p1[:, off:off + n_dec]
    known = p0 + p1
    return p0 / known.clamp_min(1e-6), known > 0.5


def decision_times():
    n = (C.TRIAL_SAMPLES // 2 - N0 - WIN) // HOP + 1
    return (C.WARMUP_S + (np.arange(n) * HOP + WIN) / C.MODEL_FS).astype(np.float32)


if __name__ == "__main__":                                      # causality + output shapes
    torch.manual_seed(0)
    net = FCTSide().eval()
    print(f"encoder {sum(p.numel() for p in net.enc.parameters()) / 1e6:.2f} M parameters")
    x = torch.randn(2, C.N_CH, 1024)
    y = x.clone()
    y[..., 600:] = torch.randn(2, C.N_CH, 424)
    s = torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        a, b = net.enc(x, s), net.enc(y, s)
    for k in ("e_full", "haz_full", "ear_full"):
        d = (a[k] - b[k]).abs()
        d = d.amax(-1) if d.dim() == 3 else d
        print(f"{k}: frames < 300 unchanged by samples >= 600: {bool(d[:, :300].max() < 1e-5)}; changed after: "
              f"{bool(d[:, 302:].max() > 1e-4)}")
