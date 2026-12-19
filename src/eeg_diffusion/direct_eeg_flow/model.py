"""Trainable middle block: a causal one-step conditional flow map F_theta(x_t, t, r, h) -> average velocity.

    x_t (B, 1024, T)  chart coordinates (at inference x_0 = m, the normalised mixture latent)
    t, r (B,)         flow times, one interval per example, broadcast over time and channels
    h (B, T, 256)     EEG memory from the adaptive smoother (Smoother) on the frozen conditioner output
    -> v (B, 1024, T) one average-velocity tensor, y_hat = m + v. No speaker axis anywhere.

in 1024 -> 256, FiLM(LN) | 6 causal depthwise-separable TCN blocks (dilations 1..32) with FiLM, S4D after blocks
3 and 6 | LN, head 256 -> 1024 (small init). Every layer is causal; forward_chunk streams it with explicit state.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rep import RepDWConv, RepLinear, reparameterize


def sinusoid(t, dim=128, scale=1000.0):
    half = dim // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * scale * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Smoother(nn.Module):
    """h_n = h_{n-1} + a_n (c_n - h_{n-1}), a_n = a_min + (a_max - a_min) p_n. Causal, state h carried across chunks."""

    def __init__(self, a_min=0.1, a_max=0.85, mode="adaptive"):
        super().__init__()
        self.a_min, self.a_max, self.mode = a_min, a_max, mode

    def coef(self, p):
        return self.a_min + (self.a_max - self.a_min) * p.clamp(0, 1)

    def forward(self, c, p, h=None):
        """c (B, T, D), p (B, T) -> h (B, T, D), a (B, T), last state (B, D). h=None: start at the first frame."""
        if self.mode == "bypass":
            return c, torch.ones_like(p), c[:, -1]
        a = self.coef(p)
        prev = c[:, 0] if h is None else h
        out = []
        for n in range(c.shape[1]):
            prev = prev + a[:, n, None] * (c[:, n] - prev)
            out.append(prev)
        return torch.stack(out, 1), a, prev


class FiLM(nn.Module):
    """(1 + gamma) * LN(x) + beta, LayerNorm over features of each frame only."""

    def __init__(self, d, d_cond, init):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.lin = nn.Linear(d_cond, 2 * d)
        nn.init.normal_(self.lin.weight, 0, init)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, cond):                                    # x (B, T, d), cond (B, T, d_cond)
        g, b = self.lin(cond).chunk(2, -1)
        return (1 + g) * self.ln(x) + b


class TCNBlock(nn.Module):
    def __init__(self, d, d_exp, kernel, dilation, d_cond, film_init, dropout=0.0, rep=None):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.film = FiLM(d, d_cond, film_init)
        if rep:                                                     # train-time overparameterization (rep.py)
            self.pw1 = RepLinear(d, d_exp, rep["lin_branches"], rep["lin_expand"])
            self.dw = RepDWConv(d_exp, kernel, dilation, rep["conv_branches"])
            self.pw2 = RepLinear(d_exp, d, rep["lin_branches"], rep["lin_expand"])
        else:
            self.pw1 = nn.Linear(d, d_exp)
            self.dw = nn.Conv1d(d_exp, d_exp, kernel, dilation=dilation, groups=d_exp)
            self.pw2 = nn.Linear(d_exp, d)
        self.pad = (kernel - 1) * dilation

    def forward(self, x, cond, cache=None):
        """x (B, T, d). cache (B, d_exp, pad) of past dw inputs or None (zero history) -> y, new cache."""
        u = self.pw1(self.film(x, cond)).transpose(1, 2)
        u = torch.cat([u.new_zeros(u.shape[0], u.shape[1], self.pad) if cache is None else cache, u], -1)
        new = u[:, :, -self.pad:]
        u = F.silu(self.dw(u)).transpose(1, 2)
        return x + self.drop(self.pw2(self.drop(u))), new


class S4D(nn.Module):
    """Diagonal state space (S4D-Lin init): A = -exp(log_a) + i pi n, dt = exp(log_dt), ZOH, real output 2 Re(C s) + D x.

    Sequence path: causal FFT convolution with the kernel K_l = 2 Re(sum_n C dB dA^l); step path: the recurrence.
    All state arithmetic in float32 / complex64.
    """

    def __init__(self, d, n_state=64, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        n = n_state // 2
        self.log_dt = nn.Parameter(torch.rand(d) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.log_a = nn.Parameter(torch.full((d, n), math.log(0.5)))
        self.a_im = nn.Parameter(math.pi * torch.arange(n).float().repeat(d, 1))
        self.C = nn.Parameter(torch.view_as_real(torch.randn(d, n, dtype=torch.cfloat) * 0.5 ** 0.5))
        self.D = nn.Parameter(torch.ones(d))

    def discrete(self):
        A = torch.complex(-torch.exp(self.log_a.float()), self.a_im.float())          # Re(A) < 0: stable
        dt = torch.exp(self.log_dt.float())[:, None]                                    # dt > 0
        dA = torch.exp(dt * A)
        dB = (dA - 1) / A
        return dA, dB, torch.view_as_complex(self.C.float())

    def kernel(self, L):
        dA, dB, C = self.discrete()
        powers = torch.exp(torch.log(dA)[..., None] * torch.arange(L, device=dA.device))  # (d, n, L)
        return 2 * torch.einsum("dn,dnl->dl", C * dB, powers).real

    def forward(self, x):                                          # (B, T, d) -> (B, T, d), zero initial state
        xf = x.float().transpose(1, 2)
        L = xf.shape[-1]
        k = self.kernel(L)
        y = torch.fft.irfft(torch.fft.rfft(xf, 2 * L) * torch.fft.rfft(k, 2 * L), 2 * L)[..., :L]
        return (y + self.D.float()[:, None] * xf).transpose(1, 2).to(x.dtype)

    def step(self, x, s):
        """Reference recurrence. x (B, T, d), s (B, d, n) complex or None -> y, final state."""
        dA, dB, C = self.discrete()
        xf = x.float()
        s = torch.zeros(x.shape[0], *dA.shape, dtype=torch.cfloat, device=x.device) if s is None else s
        ys = []
        for n in range(xf.shape[1]):
            s = dA * s + dB * xf[:, n, :, None]
            ys.append(2 * (C * s).sum(-1).real + self.D.float() * xf[:, n])
        return torch.stack(ys, 1).to(x.dtype), s

    def final_state(self, x):
        """State after consuming x with zero initial state (for handing a sequence prefix over to step())."""
        dA, dB, _ = self.discrete()
        L = x.shape[1]
        w = torch.exp(torch.log(dA)[..., None] * torch.arange(L - 1, -1, -1, device=x.device))  # dA^(L-1-l)
        return torch.einsum("dnl,bld->bdn", dB[..., None] * w, x.float().to(torch.cfloat))


class S4DLayer(nn.Module):
    def __init__(self, d, n_state, dropout=0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d)
        self.s4d = S4D(d, n_state)
        self.out = nn.Linear(d, d)

    def forward(self, x, state=None, stream=False):
        z = self.ln(x)
        if stream:
            y, state = self.s4d.step(z, state)
        else:
            y = self.s4d(z)
        return x + self.drop(self.out(F.silu(y))), state


class DirectFlow(nn.Module):
    def __init__(self, cfg, latent_dim=1024, cond_dim=256):
        super().__init__()
        m = cfg["model"]
        d = m["width"]
        rep = m.get("rep") if (m.get("rep") or {}).get("enabled") else None
        self.inp = RepLinear(latent_dim, d, rep["lin_branches"], rep["lin_expand"]) if rep else nn.Linear(latent_dim, d)
        if m.get("cue", "eeg") == "oracle":                         # ceiling run: true attended side, not EEG
            self.oracle = nn.Embedding(2, cond_dim)
        self.temb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.hproj = nn.Linear(cond_dim, d)
        self.film_in = FiLM(d, d, m["film_init"])
        p = m.get("dropout", 0.0)
        self.blocks = nn.ModuleList(TCNBlock(d, m["expansion"], m["kernel"], dl, d, m["film_init"], p, rep)
                                    for dl in m["dilations"])
        self.s4d_after = list(m["s4d_after"])
        self.s4d = nn.ModuleList(S4DLayer(d, m["s4d_state"], p) for _ in self.s4d_after)
        self.ln_out = nn.LayerNorm(d)
        if rep:
            self.head = RepLinear(d, latent_dim, rep["lin_branches"], rep["lin_expand"], out_std=m["head_init"])
        else:
            self.head = nn.Linear(d, latent_dim)
            nn.init.normal_(self.head.weight, 0, m["head_init"])
            nn.init.zeros_(self.head.bias)
        self.smoother = Smoother(m["a_min"], m["a_max"], m["memory"])

    def reparameterize(self):
        """Fold every train-time branch into one plain layer (testing / streaming); exact in eval mode."""
        return reparameterize(self)

    def cue(self, c, p, lab50=None):
        """Oracle ceiling run: c = embedding of the true attended side, p = 1 at true switches."""
        if not hasattr(self, "oracle"):
            return c, p
        lab = lab50[:, -c.shape[1]:].clamp_min(0)
        sw = torch.zeros_like(lab, dtype=c.dtype)
        sw[:, 1:] = (lab[:, 1:] != lab[:, :-1]).to(c.dtype)
        return self.oracle(lab).to(c.dtype), sw

    def cond(self, t, r, h):
        e = self.temb(torch.cat([sinusoid(t), sinusoid(r)], -1))          # (B, d): flow times
        return F.silu(self.hproj(h) + e[:, None])                         # (B, T, d)

    def forward(self, x, t, r, h):
        """Batched sequence path, zero history at the first frame."""
        cond = self.cond(t, r, h)
        z = self.film_in(self.inp(x.transpose(1, 2)), cond)
        si = 0
        for i, blk in enumerate(self.blocks, 1):
            z, _ = blk(z, cond)
            if i in self.s4d_after:
                z, _ = self.s4d[si](z)
                si += 1
        return self.head(self.ln_out(z)).transpose(1, 2)

    # ------------------------------------------------------------ streaming (deployment: t = 0, r = 1)
    def init_state(self):
        return dict(tcn=[None] * len(self.blocks), s4d=[None] * len(self.s4d), h=None)

    def forward_chunk(self, x, c, p, state):
        """x (B, 1024, k) mixture chart latents, c (B, k, 256), p (B, k) for the next k frames -> v, new state."""
        B = x.shape[0]
        h, _, h_last = self.smoother(c, p, state["h"])
        zeros = x.new_zeros(B)
        cond = self.cond(zeros, zeros + 1, h)
        z = self.film_in(self.inp(x.transpose(1, 2)), cond)
        tcn, s4 = list(state["tcn"]), list(state["s4d"])
        si = 0
        for i, blk in enumerate(self.blocks):
            z, tcn[i] = blk(z, cond, tcn[i])
            if i + 1 in self.s4d_after:
                z, s4[si] = self.s4d[si](z, s4[si], stream=True)
                si += 1
        return self.head(self.ln_out(z)).transpose(1, 2), dict(tcn=tcn, s4d=s4, h=h_last)

    def endpoint(self, m, c, p):
        """Deployment map on a whole sequence: v = F(m, 0, 1, h). Inputs: mixture chart latent and EEG only."""
        h, a, _ = self.smoother(c, p)
        zeros = m.new_zeros(m.shape[0])
        return self(m, zeros, zeros + 1, h), a
