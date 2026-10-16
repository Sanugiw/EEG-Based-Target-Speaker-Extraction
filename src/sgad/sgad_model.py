"""
State-Guided Adaptive Decision (SGAD) layer (paper Sec. 2.2) + the fixed sequential-decision baselines.

  CSD  causal state detector : e~_t = e_t + p_t; causal multi-head attention over the last W windows
                               (sliding-window KV cache == banded causal mask), u = LN(h + e~), z = LN(FFN(u) + u),
                               s^_t = sigmoid(w^T z_t + b)  (transition probability)                (Eqs. 1-3)
  AGM  adaptive gating       : g_t = g_min + (g_max - g_min) * sigmoid(b - a * s^_t), a > 0            (Eq. 4)
  recursive smoother         : d^_t = g_t * d^_{t-1} + (1 - g_t) * delta_t                             (Eq. 5)
  loss                       : BCE(sigmoid(d^_t), y_t) + l1 * BCE(s^_t, s_t) + l2 * sum_t (g_t - g_{t-1})^2   (Eq. 6)

Not specified in the paper (choices made here): s^_t is read out from z_t in R^d by a linear layer before the
sigmoid (the paper writes s^ = sigma(z_t)); sinusoidal positional encoding p_t over the window index in the
stream; FFN width 2d with GELU; dropout 0.1; initial a, b of the gate; d^_0 = delta_0; the sliding-window KV
cache is realised as a banded causal attention mask (identical result); L_smooth is summed over t per stream
and averaged over the streams of a batch; the burn-in windows are excluded from every loss term.

Improvements (off by default, so the defaults are the paper's SGAD; switched on together by the "improved"
variant of train_sgad.py):
  evidence_in  the CSD also sees the evidence: e~_t = e_t + p_t + W_ev [delta'_t, |delta'_t|]  (a switch shows up
               first as delta flipping sign, which the paper's CSD - fed e_t only - cannot see directly)
  delta_scale  delta'_t = kappa * delta_t / std(delta_train), kappa = exp(log_k) learnable (init 1): the raw
               Pearson difference is ~ +-0.1, so sigma(d^_t) stays near 0.5 and L_dec is weak / uncalibrated.
               A positive scale never changes the sign of d^_t, i.e. it only affects training.
  conf_gate    g_t = g_min + (g_max - g_min) * sigmoid(b - a s^_t - c |delta'_t|), c >= 0 (init ~ 0): a confident
               new window may override the history before the state detector fires
  pos_weight   (sgad_loss) positive-class weight in L_state, = sum(1 - s) / sum(s) over the training labels:
               switches are rare, so an unweighted L_state is minimised by never predicting a switch

Baselines on the same frozen margins delta_t:  WD (window-wise sign), PBD (switch after K consecutive identical
window decisions), EBD (fixed EMA d^_t = alpha d^_{t-1} + (1 - alpha) delta_t).
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sgad_encoders import PositionalEncoding


class SGAD(nn.Module):
    def __init__(self, d_model=64, d_k=16, window=15, g_min=0.05, g_max=0.95, dropout=0.1, ablation="none",
                 evidence_in=False, conf_gate=False, delta_scale=None):
        super().__init__()
        # delta_scale: None = paper (raw delta); a float = 1 / std(delta_train), with a learnable factor on top
        self.register_buffer("delta_norm", torch.tensor(1.0 if delta_scale is None else float(delta_scale)))
        self.log_k = None if delta_scale is None else nn.Parameter(torch.zeros(()))
        self.ev_proj = nn.Linear(2, d_model) if evidence_in else None
        self.c_raw = nn.Parameter(torch.tensor(-4.0)) if conf_gate else None      # softplus(-4) ~ 0.02
        self.window = 1 if ablation == "no_csd" else window          # w/o CSD: single-window state output
        self.g_min, self.g_max, self.ablation = g_min, g_max, ablation
        heads = max(1, d_model // d_k)
        self.pos = PositionalEncoding(d_model)
        self.mha = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * d_model, d_model))
        self.state = nn.Linear(d_model, 1)
        # g = g_min + (g_max - g_min) * sigmoid(b - a s): init g(s=0) = 0.8 (~ the EBD alpha), g(s=1) ~ 0.13
        self.a_raw = nn.Parameter(torch.tensor(math.log(math.expm1(4.0))))     # softplus(a_raw) = 4
        self.b = nn.Parameter(torch.tensor(1.6))

    def _mask(self, L, device):
        i = torch.arange(L, device=device)
        d = i[:, None] - i[None, :]
        return (d < 0) | (d >= self.window)                          # True = not allowed

    def forward(self, e, delta):
        """e (B, L, d), delta (B, L) -> dict(s (B,L) transition prob, g (B,L), d_hat (B,L))."""
        B, L, _ = e.shape
        delta = delta * self.delta_norm * (self.log_k.exp() if self.log_k is not None else 1.0)
        if self.ev_proj is not None:
            e = e + self.ev_proj(torch.stack([delta, delta.abs()], -1))
        x = self.pos(e)
        h, _ = self.mha(x, x, x, attn_mask=self._mask(L, e.device), need_weights=False)
        u = self.ln1(h + x)
        z = self.ln2(self.ffn(u) + u)
        s = torch.sigmoid(self.state(z).squeeze(-1))
        if self.ablation == "no_agm":                                # fixed mapping based on (1 - s)
            g = self.g_min + (self.g_max - self.g_min) * (1 - s)
        else:
            arg = self.b - F.softplus(self.a_raw) * s
            if self.c_raw is not None:
                arg = arg - F.softplus(self.c_raw) * delta.abs()
            g = self.g_min + (self.g_max - self.g_min) * torch.sigmoid(arg)
        return {"s": s, "g": g, "d_hat": recursive_smoother(g, delta)}


def recursive_smoother(g, delta):
    """Eq. 5, d^_0 = delta_0, d^_t = g_t d^_{t-1} + (1 - g_t) delta_t, in closed form so the whole sequence is one
    batched matrix product instead of L sequential steps:
        d^_t = sum_{k<=t} (prod_{k<j<=t} g_j) c_k,   c_0 = delta_0,  c_k = (1 - g_k) delta_k.
    The products are exp(lg_t - lg_k) with lg the cumulative sum of log g (g >= g_min > 0); entries k > t are set
    to exp(-inf) = 0, so nothing overflows; lg is summed in float64. Same result as the step-by-step loop (to float32 precision)."""
    g, delta = g.float(), delta.float()
    L = g.shape[1]
    c = torch.cat([delta[:, :1], ((1 - g) * delta)[:, 1:]], 1)
    lg = torch.cumsum(torch.log(g.double()), 1)                                 # float64: long streams
    future = torch.ones(L, L, dtype=torch.bool, device=g.device).triu(1)        # k > t
    A = torch.exp((lg[:, :, None] - lg[:, None, :]).float().masked_fill(future, float("-inf")))
    return torch.bmm(A, c[:, :, None]).squeeze(-1)


def sgad_loss(out, y, s_lab, valid, lam_state, lam_smooth, pos_weight=1.0):
    """y, s_lab float (B, L); valid bool (B, L) (padding and burn-in excluded). pos_weight = 1 is the paper's
    L_state; > 1 up-weights the (rare) switch targets."""
    # masked means over the valid windows (same values as indexing with [valid], without a GPU sync)
    m = valid.to(out["d_hat"].dtype)
    n = m.sum().clamp_min(1)
    l_dec = (F.binary_cross_entropy_with_logits(out["d_hat"], y, reduction="none") * m).sum() / n   # BCE(sigma(d^_t), y_t)
    sh = out["s"].clamp(1e-6, 1 - 1e-6)
    bce_state = -(pos_weight * s_lab * torch.log(sh) + (1 - s_lab) * torch.log(1 - sh))      # = BCE when pw = 1
    l_state = (bce_state * m).sum() / n
    pair = (valid[:, 1:] & valid[:, :-1]).to(out["g"].dtype)
    l_smooth = (((out["g"][:, 1:] - out["g"][:, :-1]) ** 2) * pair).sum(1).mean()   # sum over t, mean over streams
    loss = l_dec + lam_state * l_state + lam_smooth * l_smooth
    return loss, {"dec": l_dec.detach(), "state": l_state.detach(), "smooth": l_smooth.detach()}  # no GPU sync


def state_labels(labels, times, radius):
    """Triangular soft labels s_t = max(0, 1 - |t - t_sw| / R) around every ground-truth switch window."""
    sw = times[1:][labels[1:] != labels[:-1]]
    if len(sw) == 0:
        return np.zeros(len(labels), np.float32)
    dist = np.abs(times[:, None] - sw[None, :]).min(1)
    return np.maximum(0.0, 1.0 - dist / radius).astype(np.float32)


# ------------------------------------------------------------------ fixed baselines (numpy, per stream)
def decide_wd(delta):
    return (delta > 0).astype(int)


def decide_pbd(delta, K):
    p = decide_wd(delta)
    out = np.empty_like(p)
    state, run = p[0], 0
    for t, v in enumerate(p):
        if v != state:
            run += 1
            if run >= K:
                state, run = v, 0
        else:
            run = 0
        out[t] = state
    return out


def decide_ebd(delta, alpha):
    d = np.empty_like(delta)
    d[0] = delta[0]
    for t in range(1, len(delta)):
        d[t] = alpha * d[t - 1] + (1 - alpha) * delta[t]
    return (d > 0).astype(int)
