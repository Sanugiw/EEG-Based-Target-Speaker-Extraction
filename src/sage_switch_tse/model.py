"""SAGE's EEG-side switch mechanism, made causal and side-agnostic, for switch_tse's stay/switch filter.

SAGE (Wang et al., arXiv 2608.01623) blocks kept:  feature extractor -> soft latency alignment (Eq. 5) -> switch head
p_sw(t) (Eq. 3) -> MC-dropout uncertainty (Eq. 6) -> switch-aware temperature soft gate  g = sigmoid(alpha / tau),
tau = tau0 + lambda p_sw (Eq. 3; see SoftGate) -> switch-aware TV and uncertainty-weighted smoothness losses (Eq. 7-9).
Changes (all marked DEVIATION in config.py): every convolution and the latency shifts are causal (a streaming TSE block
may not look ahead), a causal dilated temporal model replaces the k=3 conv so the head sees ~8 s, and the head predicts
"a switch happened" instead of the left/right bias alpha: alpha is not an ear here, it is the filter's log-odds that the
listener still attends the talker in memory, so no hemispheric (side) readout is trained.
"""
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


def cpad(x, left):
    return F.pad(x, (left, 0))


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, dil=1, bias=True):
        super().__init__()
        self.pad = dil * (k - 1)
        self.conv = nn.Conv1d(cin, cout, k, dilation=dil, bias=bias)

    def forward(self, x):
        return self.conv(cpad(x, self.pad))


class FeatureExtractor(nn.Module):                         # SAGE notebook: 62 -> 32 (k7) -> 64 (k5, dil 2), BN + GELU
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv(C.N_CH, 32, 7, bias=False), nn.BatchNorm1d(32), nn.GELU(),
            CausalConv(32, C.FEAT_DIM, 5, dil=2, bias=False), nn.BatchNorm1d(C.FEAT_DIM), nn.GELU(),
            nn.Dropout(C.DROPOUT))

    def forward(self, x):
        return self.net(x)


class CausalLatencyAlignment(nn.Module):
    """e'(t) = sum_{d=0..D} w_d(t) e(t - d), w(t) = softmax of a causal conv of e (SAGE Eq. 5, one-sided)."""

    def __init__(self):
        super().__init__()
        self.D = C.MAX_SHIFT
        self.pred = nn.Sequential(CausalConv(C.FEAT_DIM, 32, 3), nn.GELU(), nn.Conv1d(32, self.D + 1, 1))

    def forward(self, f):
        w = torch.softmax(self.pred(f), 1)                                      # (B, D+1, T)
        nb = F.pad(f, (self.D, 0), mode="replicate").unfold(-1, self.D + 1, 1)  # (B, C, T, D+1), index j = e(t - D + j)
        return (nb.flip(-1) * w.permute(0, 2, 1).unsqueeze(1)).sum(-1)          # flip: index d = e(t - d)


class TCNBlock(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.net = nn.Sequential(CausalConv(ch, ch, C.TCN_K, dil), nn.GELU(), nn.Dropout(C.DROPOUT),
                                 nn.Conv1d(ch, ch, 1))
        self.norm = nn.GroupNorm(1, ch)

    def forward(self, x):                                                       # GroupNorm over (C, T) would leak the
        return x + self.net(self.norm_causal(x))                                # future: normalise per frame instead

    def norm_causal(self, x):
        m, v = x.mean(1, keepdim=True), x.var(1, keepdim=True, unbiased=False)
        return (x - m) / (v + 1e-5).sqrt() * self.norm.weight.view(1, -1, 1) + self.norm.bias.view(1, -1, 1)


class SwitchDetector(nn.Module):
    """EEG (B, 62, T) -> (B, 2, T/8) at 16 Hz: [switch logit, alpha = left-vs-right logit]. Causal: frame k uses samples < 8(k+1)."""

    def __init__(self):
        super().__init__()
        self.features = FeatureExtractor()
        self.align = CausalLatencyAlignment()
        self.inp = nn.Conv1d(C.FEAT_DIM, C.GATE_HID, 1)
        self.tcn = nn.Sequential(*[TCNBlock(C.GATE_HID, d) for d in C.TCN_DIL])
        self.heads = nn.Conv1d(C.GATE_HID, 2, 1)             # channel 0: p_sw logit; 1: SAGE's alpha (left-vs-right bias)

    def forward(self, eeg):
        f = self.align(self.features(eeg))
        f = F.avg_pool1d(f, C.POOL, C.POOL)                                     # causal: frame k = samples 8k..8k+7
        return self.heads(self.tcn(self.inp(f)))                                 # (B, 2, T/8)


@contextmanager
def dropout_only(module):
    was = module.training
    module.eval()
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    try:
        yield
    finally:
        module.train(was)


@torch.no_grad()
def mc_switch(model, eeg, passes=C.MC_EVAL):
    """K dropout passes -> mean p_sw, uncertainty u = std_k p_sw (causal: no normalisation over the trial), mean alpha logit."""
    with dropout_only(model):
        o = torch.stack([model(eeg) for _ in range(passes)])
    p = torch.sigmoid(o[:, :, 0])
    return p.mean(0), p.std(0, unbiased=False), o[:, :, 1].mean(0)


# ================================================================ SAGE losses
def switch_losses(logit, target, valid=None):
    """BCE on the bump target + switch-aware TV (Eq. 8: smoothing relaxed where p_sw is high) as in the notebook."""
    bce = F.binary_cross_entropy_with_logits(logit, target, pos_weight=torch.tensor(C.POS_WEIGHT, device=logit.device),
                                             reduction="none")
    p = torch.sigmoid(logit)
    tv = ((1 - C.BETA_SW * p.detach()[:, 1:]) * (p[:, 1:] - p[:, :-1]).abs()).mean()
    return bce.mean(), tv


def smooth_unc(p_list):
    """Uncertainty-weighted smoothness (Eq. 7): where the K dropout passes disagree, penalise jitter more."""
    p = torch.stack(p_list)
    u = p.var(0, unbiased=False).detach()
    u = u / u.amax(-1, keepdim=True).clamp_min(1e-8)
    return (u[:, 1:] * (p.mean(0)[:, 1:] - p.mean(0)[:, :-1]).abs()).mean()


# ================================================================ soft gate on the filter's belief (Eq. 3-4 adapted)
def soft_gate(p_other, p_sw, u, tau0, lam, mu, gamma):
    """alpha = log-odds that the listener still attends the talker in memory (from the filter), temperature
    tau = tau0 + lam * p_sw + mu * u (softer where a switch is likely or the EEG is unreliable), g = sigmoid(alpha / tau).
    Guidance weight w = (2g - 1)_+ ** gamma (0 = mixture, 1 = memory talker); gamma = 0 -> hard output."""
    po = p_other.clip(1e-4, 1 - 1e-4)
    alpha = torch.log((1 - po) / po)
    tau = tau0 + lam * p_sw + mu * u
    g = torch.sigmoid(alpha / tau)
    return torch.ones_like(g) if gamma == 0 else (2 * g - 1).clamp_min(0) ** gamma
