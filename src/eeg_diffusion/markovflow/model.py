"""EEG-MarkovFlow: the middle block only (DAC, NODE_V2 and the conditioner are those of direct_eeg_flow, frozen).

    c (B, T, 256), p (B, T)   frozen conditioner output and NODE_V2 hazard at 50 Hz
    MarkovCue                 ear evidence l_n = linear(c_n); causal two-state HMM filter on the attended side with
                              switch probability s_n = sigmoid(w logit(p_n) + b); pi_n = P(attend left | EEG up to n);
                              soft cue q_n = pi_n e_L + (1 - pi_n) e_R                       (Heintz 2025; CRF 2026)
    generator                 in 1024 -> d | 8 causal DiCo blocks (pointwise, causal depthwise conv, compact
                              channel attention on a causal running mean, pointwise; Rep branches folded at test),
                              FiLM(q, t, r) in every block, causal sliding-window attention (4 s) after every 2nd
                              block | x-prediction head d -> 1024: x_hat = clean target chart latent        (DiCo, JiT)
    output                    average velocity v = (x_hat - x_t) / (1 - t), so the shared flow / interval / waveform
                              losses of direct_eeg_flow apply unchanged ("x-prediction with a v-loss"); one step
                              y_hat = m + v(m, 0, 1) = x_hat                                         (MeanFlow / AlphaFlow)
    align                     MLP on block-4 features, matched to frozen WavLM features of the clean target (REPA)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..direct_eeg_flow.model import FiLM, sinusoid
from ..direct_eeg_flow.rep import RepDWConv, RepLinear, reparameterize


class MarkovCue(nn.Module):
    """Causal HMM filter over the attended side. Called like direct_eeg_flow's Smoother: (c, p, state) -> h, pi, last."""

    def __init__(self, cond_dim=256, s_bias=-3.0):
        super().__init__()
        self.ear = nn.Linear(cond_dim, 1)
        nn.init.normal_(self.ear.weight, 0, 0.01)
        nn.init.zeros_(self.ear.bias)
        self.sw_w = nn.Parameter(torch.tensor(1.0))
        self.sw_b = nn.Parameter(torch.tensor(s_bias))
        self.e = nn.Parameter(torch.randn(2, cond_dim) * 0.5)        # e_L, e_R
        self.last_logit = None

    def forward(self, c, p, state=None):
        with torch.autocast("cuda", enabled=False):
            c, p = c.float(), p.float()
            ell = self.ear(c).squeeze(-1)                                         # (B, T) log P(c|L) / P(c|R)
            pc = p.clamp(1e-4, 1 - 1e-4)
            s = torch.sigmoid(self.sw_w * torch.log(pc / (1 - pc)) + self.sw_b).clamp(1e-4, 0.5)
            pi0 = c.new_full((c.shape[0],), 0.5) if state is None else state
            logit = self.filter(ell, s, pi0)
            self.last_logit = logit
            prob = torch.sigmoid(logit)
            h = prob[..., None] * self.e[0] + (1 - prob[..., None]) * self.e[1]
        return h, prob, prob[:, -1]

    @staticmethod
    def filter(ell, s, pi0):
        """Forward algorithm alpha_n = alpha_{n-1} A_n, A_n[i, j] = T_n[i, j] e_n[j], as a parallel prefix product of
        2x2 matrices in log space (Hillis-Steele, log2 T steps). Returns logit P(left | 1..n), (B, T)."""
        ls, l1s = torch.log(s), torch.log1p(-s)                                  # (B, T)
        logT = torch.stack([torch.stack([l1s, ls], -1), torch.stack([ls, l1s], -1)], -2)   # (B, T, 2, 2) [from, to]
        loge = torch.stack([ell / 2, -ell / 2], -1)                               # (B, T, 2) emission (L, R)
        P = logT + loge[:, :, None, :]
        d, T = 1, ell.shape[1]
        while d < T:                                                             # P[n] = P[n-d] (x) P[n]
            prev = P[:, :-d]
            comb = torch.logsumexp(prev[..., :, :, None] + P[:, d:, None, :, :], dim=-2)
            P = torch.cat([P[:, :d], comb], 1)
            d *= 2
        a0 = torch.stack([torch.log(pi0.clamp(1e-6, 1)), torch.log((1 - pi0).clamp(1e-6, 1))], -1)  # (B, 2)
        alpha = torch.logsumexp(a0[:, None, :, None] + P, dim=-2)                  # (B, T, 2)
        return alpha[..., 0] - alpha[..., 1]

    def filter_loop(self, ell, s, pi0):
        """Reference sequential recursion (tests only)."""
        pi, out = pi0, []
        for n in range(ell.shape[1]):
            pred = (1 - s[:, n]) * pi + s[:, n] * (1 - pi)
            lg = ell[:, n] + torch.log(pred) - torch.log(1 - pred)
            pi = torch.sigmoid(lg)
            out.append(lg)
        return torch.stack(out, 1)

    def state_loss(self, lab50):
        """Cross-entropy of P(left) against the true attended side (lab 0 = left), back-propagated through the filter."""
        logit = self.last_logit
        lab = lab50[:, -logit.shape[1]:]
        ok = (lab >= 0).float()
        bce = F.binary_cross_entropy_with_logits(logit, (lab == 0).float(), reduction="none")
        return (bce * ok).sum() / ok.sum().clamp_min(1)


class DiCoBlock(nn.Module):
    """FiLM -> pointwise -> causal depthwise conv -> SiLU -> compact channel attention (causal) -> pointwise, residual."""

    def __init__(self, d, d_exp, kernel, dilation, d_cond, film_init, dropout, rep):
        super().__init__()
        self.film = FiLM(d, d_cond, film_init)
        if rep:
            self.pw1 = RepLinear(d, d_exp, rep["lin_branches"], rep["lin_expand"])
            self.dw = RepDWConv(d_exp, kernel, dilation, rep["conv_branches"])
            self.pw2 = RepLinear(d_exp, d, rep["lin_branches"], rep["lin_expand"])
        else:
            self.pw1, self.pw2 = nn.Linear(d, d_exp), nn.Linear(d_exp, d)
            self.dw = nn.Conv1d(d_exp, d_exp, kernel, dilation=dilation, groups=d_exp)
        r = max(16, d_exp // 8)
        self.ca = nn.Sequential(nn.Linear(d_exp, r), nn.SiLU(), nn.Linear(r, d_exp))
        nn.init.zeros_(self.ca[2].weight)
        nn.init.constant_(self.ca[2].bias, 2.0)                                    # gate starts near 0.88
        self.pad = (kernel - 1) * dilation
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cond):
        u = self.pw1(self.film(x, cond)).transpose(1, 2)
        u = F.silu(self.dw(F.pad(u, (self.pad, 0)))).transpose(1, 2)               # (B, T, d_exp)
        n = torch.arange(1, u.shape[1] + 1, device=u.device, dtype=torch.float32)[None, :, None]
        g = torch.sigmoid(self.ca((u.float().cumsum(1) / n).to(u.dtype)))          # causal running mean
        return x + self.drop(self.pw2(self.drop(u * g)))


class CausalAttention(nn.Module):
    """Pre-LN multi-head self-attention over the last `window` frames (sliding causal mask), residual."""

    def __init__(self, d, heads, window, dropout):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.h, self.window, self.p = heads, window, dropout

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        i = torch.arange(T, device=x.device)
        mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return x + self.out(y.transpose(1, 2).reshape(B, T, d))


class MarkovFlow(nn.Module):
    def __init__(self, cfg, latent_dim=1024, cond_dim=256):
        super().__init__()
        m = cfg["model"]
        d = m["width"]
        rep = m.get("rep") if (m.get("rep") or {}).get("enabled") else None
        p = m.get("dropout", 0.0)
        self.smoother = MarkovCue(cond_dim, m.get("switch_bias", -3.0))      # name kept: the shared Flow calls it
        self.inp = RepLinear(latent_dim, d, rep["lin_branches"], rep["lin_expand"]) if rep else nn.Linear(latent_dim, d)
        self.temb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.hproj = nn.Linear(cond_dim, d)
        self.film_in = FiLM(d, d, m["film_init"])
        self.blocks = nn.ModuleList(DiCoBlock(d, m["expansion"], m["kernel"], dl, d, m["film_init"], p, rep)
                                    for dl in m["dilations"])
        self.attn_after = list(m["attn_after"])
        self.attn = nn.ModuleList(CausalAttention(d, m["heads"], m["attn_window"], p) for _ in self.attn_after)
        self.align_after = m.get("align_after", 4)
        self.align = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, m.get("align_dim", 768)))
        self.ln_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, latent_dim)                                 # x-prediction (plain: folded nothing)
        nn.init.normal_(self.head.weight, 0, m["head_init"])
        nn.init.zeros_(self.head.bias)
        self.t_floor = m.get("t_floor", 0.05)
        self.param = m.get("param", "x")                                     # x: x-prediction | v: velocity
        self._feat = None

    def reparameterize(self):
        return reparameterize(self)

    def cue(self, c, p, lab50=None):
        return c, p

    def state_loss(self, lab50):
        return self.smoother.state_loss(lab50)

    def cond(self, t, r, h):
        e = self.temb(torch.cat([sinusoid(t), sinusoid(r)], -1))
        return F.silu(self.hproj(h.to(e.dtype)) + e[:, None])

    def forward(self, x, t, r, h):
        """x (B, 1024, T) at flow time t, interval end r, soft cue h (B, T, 256) -> average velocity (B, 1024, T)."""
        cond = self.cond(t, r, h)
        z = self.film_in(self.inp(x.transpose(1, 2)), cond)
        ai = 0
        for i, blk in enumerate(self.blocks, 1):
            z = blk(z, cond)
            if i in self.attn_after:
                z = self.attn[ai](z)
                ai += 1
            if i == self.align_after:
                self._feat = z
        out = self.head(self.ln_out(z)).transpose(1, 2)
        if self.param == "v":                                    # velocity form: starts at the mixture (v = 0)
            return out
        x_hat = out
        one_minus_t = (1 - t).clamp_min(self.t_floor).to(x_hat.dtype)[:, None, None]
        return (x_hat - x.to(x_hat.dtype)) / one_minus_t

    def aligned(self):
        return self.align(self._feat)

    def endpoint(self, m, c, p):
        h, prob, _ = self.smoother(c, p)
        zeros = m.new_zeros(m.shape[0])
        return self(m, zeros, zeros + 1, h), prob
