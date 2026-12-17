"""Objective: alpha-flow-style interval loss + deployment-endpoint MSE + decoded-waveform SI-SDR and MR-STFT.

Interval: t < r ~ sorted U(0,1), tau = t + alpha (r - t), x_s = m + s u (u = y - m in the shared chart).
  v_target = alpha u + (1 - alpha) F_ema(x_tau, tau, r, h)           (teacher skipped at alpha = 1)
  L_flow   = w_i MSE(F(x_t, t, r, h), v_target) + w_e MSE(F(m, 0, 1, h), u)
This is a proposed variant inspired by alpha-flow / MeanFlow, not a replication of either.
"""
import math

import torch
import torch.nn.functional as F


def alpha_at(step, total, lc):
    f = step / max(1, total)
    if f <= lc["alpha_hold"]:
        return lc["alpha_start"]
    if f >= lc["alpha_end_at"]:
        return lc["alpha_end"]
    k = (f - lc["alpha_hold"]) / (lc["alpha_end_at"] - lc["alpha_hold"])
    return lc["alpha_end"] + 0.5 * (lc["alpha_start"] - lc["alpha_end"]) * (1 + math.cos(math.pi * k))


def sample_interval(B, device, min_gap=1e-3):
    tr = torch.rand(B, 2, device=device).sort(-1).values
    bad = (tr[:, 1] - tr[:, 0]) < min_gap
    while bad.any():
        tr[bad] = torch.rand(int(bad.sum()), 2, device=device).sort(-1).values
        bad = (tr[:, 1] - tr[:, 0]) < min_gap
    return tr[:, 0], tr[:, 1]


def masked_mse(a, b, mask):
    """a, b (B, D, T); mask (B, T) of scored frames -> mean over scored elements."""
    se = ((a.float() - b.float()) ** 2).mean(1)
    return (se * mask).sum() / mask.sum().clamp_min(1)


def neg_si_sdr(est, ref, valid, eps=1e-8):
    """Zero-mean SI-SDR per example, FP32, averaged over valid examples (silent targets excluded)."""
    est, ref = est.float(), ref.float()
    est, ref = est - est.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True)
    a = (est * ref).sum(-1, keepdim=True) / ((ref * ref).sum(-1, keepdim=True) + eps)
    t = a * ref
    s = 10 * torch.log10(((t * t).sum(-1) + eps) / (((est - t) ** 2).sum(-1) + eps))
    return -(s * valid).sum() / valid.sum().clamp_min(1)


def mrstft(est, ref, ffts=(256, 512, 1024), eps=1e-7):
    """Spectral convergence + log magnitude L1, Hann, hop n/4, averaged over resolutions."""
    est, ref = est.float(), ref.float()
    total = 0.0
    for n in ffts:
        w = torch.hann_window(n, device=est.device)
        E = torch.stft(est, n, n // 4, window=w, return_complex=True).abs()
        R = torch.stft(ref, n, n // 4, window=w, return_complex=True).abs()
        sc = torch.linalg.norm(R - E, dim=(1, 2)) / torch.linalg.norm(R, dim=(1, 2)).clamp_min(eps)
        lm = (torch.log(E.clamp_min(eps)) - torch.log(R.clamp_min(eps))).abs().mean((1, 2))
        total = total + (sc + lm).mean()
    return total / len(ffts)
