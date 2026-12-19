"""SAGE: Conv-TasNet separator (paper Eq. 1) + EEG feature extractor, latency-compensated alignment (Eq. 5),
switch-aware soft gate (Eq. 3-4) and MC-dropout uncertainty (Eq. 6); output s = g s1 + (1 - g) s2 (Eq. 2).
The EEG modules are those of src/sage/sage.ipynb."""
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ================================================================ Conv-TasNet
class GLN(nn.Module):
    """Global layer norm over (channels, time)."""

    def __init__(self, ch):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, ch, 1))
        self.b = nn.Parameter(torch.zeros(1, ch, 1))

    def forward(self, x):
        m = x.mean((1, 2), keepdim=True)
        v = (x - m).pow(2).mean((1, 2), keepdim=True)
        return self.g * (x - m) / (v + 1e-8).sqrt() + self.b


class TCNBlock(nn.Module):
    def __init__(self, dil):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(C.B_CH, C.H_CH, 1), nn.PReLU(), GLN(C.H_CH),
            nn.Conv1d(C.H_CH, C.H_CH, C.P_KER, dilation=dil, padding=dil * (C.P_KER - 1) // 2, groups=C.H_CH),
            nn.PReLU(), GLN(C.H_CH))
        self.res = nn.Conv1d(C.H_CH, C.B_CH, 1)
        self.skip = nn.Conv1d(C.H_CH, C.SC_CH, 1)

    def forward(self, x):
        y = self.net(x)
        return x + self.res(y), self.skip(y)


class ConvTasNet(nn.Module):
    """mixture (B, T) -> two streams (B, 2, T), fixed order [left-ear talker, right-ear talker]."""

    def __init__(self):
        super().__init__()
        self.stride = C.L_FILT // 2
        self.encoder = nn.Conv1d(1, C.N_FILT, C.L_FILT, stride=self.stride, bias=False)
        self.norm = GLN(C.N_FILT)
        self.bottleneck = nn.Conv1d(C.N_FILT, C.B_CH, 1)
        self.repeats = nn.ModuleList(
            nn.ModuleList(TCNBlock(2 ** x) for x in range(C.X_BLK)) for _ in range(C.R_REP))
        self.mask_head = nn.Sequential(nn.PReLU(), nn.Conv1d(C.SC_CH, C.N_SRC * C.N_FILT, 1))
        self.decoder = nn.ConvTranspose1d(C.N_FILT, 1, C.L_FILT, stride=self.stride, bias=False)

    def forward(self, mix):
        T = mix.shape[-1]
        pad = (-(T - C.L_FILT) % self.stride) if T > C.L_FILT else C.L_FILT - T
        w = F.relu(self.encoder(F.pad(mix, (0, pad))[:, None]))          # (B, N, K)
        x = self.bottleneck(self.norm(w))
        skip = 0
        for rep in self.repeats:
            for blk in rep:
                x, s = blk(x)
                skip = skip + s
        masks = torch.sigmoid(self.mask_head(skip)).view(w.shape[0], C.N_SRC, C.N_FILT, -1)
        out = self.decoder((masks * w[:, None]).flatten(0, 1))               # (B*2, 1, T')
        return out.view(w.shape[0], C.N_SRC, -1)[..., :T]

    def freeze_for_stage2(self):
        """Partially freeze: only the last TCN repeat and the mask head stay trainable."""
        for p in self.parameters():
            p.requires_grad_(False)
        for p in list(self.repeats[-1].parameters()) + list(self.mask_head.parameters()):
            p.requires_grad_(True)


# ================================================================ EEG side (from sage.ipynb)
class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(C.N_EEG_CH, 32, 7, padding=3, bias=False), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, C.FEAT_DIM, 5, dilation=2, padding=4, bias=False), nn.BatchNorm1d(C.FEAT_DIM), nn.GELU(),
            nn.Dropout(C.DROPOUT))

    def forward(self, eeg):
        return self.net(eeg)


class LatencyAlignment(nn.Module):
    """e'(t) = sum_{d=-D..D} w_d(t) e(t - d), w(t) a softmax predicted per time step (Eq. 5)."""

    def __init__(self):
        super().__init__()
        self.D = C.MAX_SHIFT
        self.pred = nn.Sequential(nn.Conv1d(C.FEAT_DIM, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv1d(32, 2 * self.D + 1, 1))

    def forward(self, f):
        w = torch.softmax(self.pred(f), 1)
        nb = F.pad(f, (self.D, self.D), mode="replicate").unfold(-1, 2 * self.D + 1, 1).flip(-1)
        return (nb * w.permute(0, 2, 1).unsqueeze(1)).sum(-1)


class SwitchAwareGate(nn.Module):
    """alpha(t), p_sw(t) -> g_temp = sigmoid(alpha / (tau0 + lambda p_sw)) (Eq. 3) -> local diffusion around the
    switch centres (peaks of p_sw) with a learnable width sigma(t0) (Eq. 4)."""

    def __init__(self):
        super().__init__()
        self.temporal = nn.Sequential(nn.Conv1d(C.FEAT_DIM, C.GATE_HID, 3, padding=1), nn.GELU(), nn.Dropout(C.DROPOUT))
        self.alpha_head = nn.Conv1d(C.GATE_HID, 1, 1)
        self.switch_head = nn.Conv1d(C.GATE_HID, 1, 1)
        self.sigma_head = nn.Conv1d(C.GATE_HID, 1, 1)

    def diffuse(self, g, p_sw, sigma):
        r = C.DIFF_RADIUS
        B, _, T = g.shape
        det = p_sw.detach()
        centres = torch.nonzero(((det >= C.PEAK_TH) & (det >= F.max_pool1d(det, 3, 1, 1)))[:, 0])
        if centres.numel() == 0:
            return g
        off = torch.arange(-r, r + 1, device=g.device)
        b, t0 = centres[:, 0], centres[:, 1]
        k = torch.exp(-0.5 * (off[None].to(g.dtype) / sigma[b, 0, t0][:, None]) ** 2)
        k = k / k.sum(-1, keepdim=True)
        nb = F.pad(g, (r, r), mode="replicate").unfold(-1, 2 * r + 1, 1)[:, 0]   # (B, T, 2r+1)
        pos = t0[:, None] + off[None]
        ok = (pos >= 0) & (pos < T)
        pos = pos.clamp(0, T - 1)
        smoothed = (nb[b[:, None], pos] * k[:, None]).sum(-1) * ok                 # (n, 2r+1)
        idx = (b[:, None] * T + pos).reshape(-1)
        acc = torch.zeros(B * T, device=g.device, dtype=g.dtype).scatter_add(0, idx, smoothed.reshape(-1))
        cov = torch.zeros(B * T, device=g.device, dtype=g.dtype).scatter_add(0, idx, ok.to(g.dtype).reshape(-1))
        acc, cov = acc.view(B, 1, T), cov.view(B, 1, T)
        return torch.where(cov > 0, acc / cov.clamp_min(1.0), g).clamp(0.0, 1.0)

    def forward(self, f):
        h = self.temporal(f)
        alpha = self.alpha_head(h)
        sw_logit = self.switch_head(h)
        p_sw = torch.sigmoid(sw_logit)
        g_temp = torch.sigmoid(alpha / (C.TAU0 + C.LAMBDA_T * p_sw))
        sigma = C.SIGMA_MIN + (C.SIGMA_MAX - C.SIGMA_MIN) * torch.sigmoid(self.sigma_head(h))
        return dict(gate=self.diffuse(g_temp, p_sw, sigma), gate_temp=g_temp, alpha=alpha,
                    switch_logit=sw_logit, p_switch=p_sw)


class EEGGate(nn.Module):
    """EEG (B, 62, T_eeg) -> gate g(t) in [0, 1] at EEG rate (1 = left stream), p_sw(t), ..."""

    def __init__(self):
        super().__init__()
        self.features = FeatureExtractor()
        self.align = LatencyAlignment()
        self.gate = SwitchAwareGate()

    def forward(self, eeg):
        return self.gate(self.align(self.features(eeg)))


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
def mc_gate(eeg_model, eeg, passes):
    """K stochastic passes with dropout on -> mean gate, uncertainty u(t) = Var_k g / max_t Var (Eq. 6)."""
    with dropout_only(eeg_model):
        g = torch.stack([eeg_model(eeg)["gate"] for _ in range(passes)])
    var = g.var(0, unbiased=False)
    return g.mean(0), var / var.amax(-1, keepdim=True).clamp_min(1e-8)


def to_audio_rate(x, n, mode="linear"):
    """(B, 1, T_eeg) -> (B, n)."""
    if mode == "nearest":
        idx = (torch.arange(n, device=x.device) * x.shape[-1] // n).clamp(max=x.shape[-1] - 1)
        return x[:, 0, idx]
    return F.interpolate(x, size=n, mode="linear", align_corners=False)[:, 0]


class SAGE(nn.Module):
    def __init__(self):
        super().__init__()
        self.sep = ConvTasNet()
        self.eeg = EEGGate()


# ================================================================ metric
def si_sdr(est, ref, eps=1e-8):
    """(..., T) -> (...) dB, zero-mean."""
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    s = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10(s.pow(2).sum(-1) / ((est - s).pow(2).sum(-1) + eps) + eps)
