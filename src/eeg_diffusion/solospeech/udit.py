"""uDiT: diffusion transformer with long skip connections (SoloSpeech target extractor, Fig. 3, reduced size).

Block: AdaLN(t) -> multi-head self-attention (RoPE) -> pre-norm multi-head cross-attention to the condition tokens
(RoPE on queries and keys, both on the 50 Hz grid) -> AdaLN(t) -> SiLU MLP; residual connections, adaLN-Zero gates.
Long skips (U-ViT style): the output of shallow block i is concatenated to the input of deep block L-1-i and
projected back to the hidden size.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope(x, base=10000.0):
    """Rotary embedding on (B, H, T, dh) with positions 0..T-1."""
    T, dh = x.shape[-2], x.shape[-1]
    inv = 1.0 / base ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh)
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * inv
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, d_kv=None, dropout=0.0):
        super().__init__()
        self.h, self.dropout = heads, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d_kv or d, 2 * d)
        self.o = nn.Linear(d, d)
        self.last_weights = None
        self.keep_weights = False

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        B, T, D = x.shape
        split = lambda t: t.view(B, t.shape[1], self.h, D // self.h).transpose(1, 2)
        q = rope(split(self.q(x)))
        k, v = self.kv(ctx).chunk(2, -1)
        k, v = rope(split(k)), split(v)
        if self.keep_weights:
            w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(D // self.h), -1)
            self.last_weights = w.detach().float().mean(1).cpu()
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.o(a.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, heads, ffn, dropout, skip=False):
        super().__init__()
        self.skip = nn.Linear(2 * d, d) if skip else None
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d, elementwise_affine=False, eps=1e-6) for _ in range(3))
        self.nc = nn.LayerNorm(d)
        self.sa = Attention(d, heads, dropout=dropout)
        self.ca = Attention(d, heads, dropout=dropout)
        self.mlp = nn.Sequential(nn.Linear(d, ffn), nn.SiLU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, temb, cond, skip=None):
        if self.skip is not None:
            x = self.skip(torch.cat([x, skip], -1))
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(temb)[:, None].chunk(6, -1)
        x = x + g1 * self.drop(self.sa(self.n1(x) * (1 + sc1) + sh1))
        x = x + self.drop(self.ca(self.n2(x), self.nc(cond)))
        return x + g2 * self.drop(self.mlp(self.n3(x) * (1 + sc2) + sh2))


def timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    f = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * f
    return torch.cat([a.cos(), a.sin()], -1)


class UDiT(nn.Module):
    def __init__(self, latent_dim=1024, hidden_dim=256, num_layers=8, num_heads=8, ffn_dim=1024, dropout=0.1,
                 long_skip_connections=True, **_):
        super().__init__()
        assert num_layers % 2 == 0
        d = hidden_dim
        self.d = d
        self.inp = nn.Linear(2 * latent_dim, d)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        half = num_layers // 2
        self.down = nn.ModuleList(Block(d, num_heads, ffn_dim, dropout) for _ in range(half))
        self.up = nn.ModuleList(Block(d, num_heads, ffn_dim, dropout, skip=long_skip_connections)
                                for _ in range(half))
        self.long_skip = long_skip_connections
        self.n_out = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, latent_dim)
        for m in (self.ada_out[-1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x_t, z_mix, t, cond):
        """x_t, z_mix (B, T, latent); t (B,); cond (B, Tc, d) -> velocity (B, T, latent)."""
        h = self.inp(torch.cat([x_t, z_mix], -1))
        temb = self.t_mlp(timestep_embedding(t, self.d))
        skips = []
        for blk in self.down:
            h = blk(h, temb, cond)
            skips.append(h)
        for blk in self.up:
            h = blk(h, temb, cond, skips.pop() if self.long_skip else None)
        sh, sc = self.ada_out(temb)[:, None].chunk(2, -1)
        return self.out(self.n_out(h) * (1 + sc) + sh)

    def cross_attention_modules(self):
        return [b.ca for b in list(self.down) + list(self.up)]
