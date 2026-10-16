"""Score network s_theta(x_t, y, t, e_ts): an NCSN++-style U-Net (paper Sec. 4.3, Fig. 2).

* input   (x_t, y) as real/imag channels -> 4 x 128 x T
* 4 encoder / decoder levels, 2 ResNet blocks each, no attention, BigGAN-style up/down ResNet
  blocks (average-pool / nearest instead of the optional FIR filters)
* time:    t -> Gaussian Fourier features -> Linear -> Swish -> Linear -> e_t   (512-d)
* speaker: e_ts (ECAPA-TDNN, 192-d) -> Linear -> Swish -> Linear -> e_spk     (512-d)
* every ResNet block adds ONE of them as a per-channel bias after its first conv, alternating
  e_t, e_spk, e_t, ... from block to block (Fig. 2, "alternates every ResNet-block").

Parametrisation: the network predicts the (complex) noise z of Eq. 9 and the score is
s = -z_hat / sigma(t). The loss |z_hat - z|^2 equals Eq. 11 weighted by sigma(t)^2, which is how
SGMSE+ ([19], the paper's reference implementation) trains it: err = score * sigma + z.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


def _gn(ch):
    return nn.GroupNorm(min(32, ch // 4), ch, eps=1e-6)


class GaussianFourier(nn.Module):
    def __init__(self, dim, scale):
        super().__init__()
        self.register_buffer("W", torch.randn(dim // 2) * scale)

    def forward(self, t):
        p = t[:, None] * self.W[None] * 2 * math.pi
        return torch.cat([p.sin(), p.cos()], -1)


class ResBlock(nn.Module):
    """GN -> Swish -> (up/down) -> Conv -> + cond bias -> GN -> Swish -> Dropout -> Conv, + skip."""

    def __init__(self, cin, cout, cond_dim, up=False, down=False, dropout=0.0):
        super().__init__()
        self.up, self.down = up, down
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.bias = nn.Linear(cond_dim, cout)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.c2.weight), nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if (cin != cout or up or down) else nn.Identity()

    def _resample(self, h):
        if self.up:
            return F.interpolate(h, scale_factor=2, mode="nearest")
        if self.down:
            return F.avg_pool2d(h, 2)
        return h

    def forward(self, x, cond):
        h = self._resample(F.silu(self.n1(x)))
        h = self.c1(h) + self.bias(F.silu(cond))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return (self.skip(self._resample(x)) + h) / math.sqrt(2.0)


class ScoreNet(nn.Module):
    def __init__(self, nf=C.NF, ch_mult=C.CH_MULT, num_res=C.NUM_RES_BLOCKS, temb=C.TEMB_DIM,
                 emb_dim=C.EMB_DIM, dropout=C.DROPOUT, fourier_scale=C.FOURIER_SCALE):
        super().__init__()
        self.fourier = GaussianFourier(nf, fourier_scale)
        self.t_mlp = nn.Sequential(nn.Linear(nf, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.s_mlp = nn.Sequential(nn.Linear(emb_dim, temb), nn.SiLU(), nn.Linear(temb, temb))

        self.conv_in = nn.Conv2d(4, nf, 3, padding=1)
        chans, ch = [nf], nf
        self.down = nn.ModuleList()
        for lvl, m in enumerate(ch_mult):
            for _ in range(num_res):
                self.down.append(ResBlock(ch, nf * m, temb, dropout=dropout))
                ch = nf * m
                chans.append(ch)
            if lvl != len(ch_mult) - 1:
                self.down.append(ResBlock(ch, ch, temb, down=True, dropout=dropout))
                chans.append(ch)
        self.mid = nn.ModuleList([ResBlock(ch, ch, temb, dropout=dropout) for _ in range(2)])
        self.upb = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res + 1):
                self.upb.append(ResBlock(ch + chans.pop(), nf * m, temb, dropout=dropout))
                ch = nf * m
            if lvl != 0:
                self.upb.append(ResBlock(ch, ch, temb, up=True, dropout=dropout))
        self.n_out = _gn(ch)
        self.conv_out = nn.Conv2d(ch, 2, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight), nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, y, t, e_ts):
        """x, y: (B, 1, F, T) complex; t: (B,); e_ts: (B, 192) -> predicted noise (B, 1, F, T) complex."""
        h = torch.cat([x.real, x.imag, y.real, y.imag], 1)
        conds = (self.t_mlp(self.fourier(t)), self.s_mlp(e_ts))
        k = 0

        def blk(b, h):
            nonlocal k
            out = b(h, conds[k % 2])                 # alternate e_t / e_spk every ResNet block
            k += 1
            return out

        h = self.conv_in(h)
        hs = [h]
        for b in self.down:
            h = blk(b, h)
            hs.append(h)
        for b in self.mid:
            h = blk(b, h)
        for b in self.upb:
            if not b.up:
                h = torch.cat([h, hs.pop()], 1)
            h = blk(b, h)
        h = self.conv_out(F.silu(self.n_out(h)))
        return torch.complex(h[:, :1].float(), h[:, 1:].float())


class DiffSpEx(nn.Module):
    """ScoreNet + the SDE glue: score(x, y, t, e) = -z_hat / sigma(t)."""

    def __init__(self, sde, **kw):
        super().__init__()
        self.net, self.sde = ScoreNet(**kw), sde

    def forward(self, x, y, t, e_ts):
        return self.net(x, y, t, e_ts)

    def score(self, x, y, t, e_ts):
        return -self.net(x, y, t, e_ts) / self.sde.std(t)[:, None, None, None]

    def loss(self, x0, y, e_ts, t_eps=C.T_EPS):
        """Denoising score matching (Eq. 11, sigma^2-weighted): E |z_hat(x_t) - z|^2."""
        t = torch.rand(x0.shape[0], device=x0.device) * (1 - t_eps) + t_eps
        xt, z, _ = self.sde.perturb(x0, y, t)
        err = self.net(xt, y, t, e_ts) - z
        return (err.real ** 2 + err.imag ** 2).mean()


def n_params(m):
    return sum(p.numel() for p in m.parameters())
