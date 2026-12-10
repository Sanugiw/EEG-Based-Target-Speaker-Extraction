"""Generative back-end (spec eqs. 9-10, section 7): semantic tokens, then flow matching on DAC latents.

Both stages see the same frame-aligned 50 Hz conditioning: C(t) (gated candidate SSL features, eq. 8) and F_mix
(mixture SSL features), each through its own LayerNorm + projection.

    SemanticGen   q ~ p(q | C, F_mix): a 2-layer transformer encoder turns [C; F_mix] into a memory; a 6-layer
                  transformer decoder predicts the k-means token of every frame. "ar": causal self-attention over
                  the previous tokens (teacher forcing in training, top-k sampling at inference), cross-attention
                  to the memory, memory also added frame by frame; "nar": the same network, no token input, one
                  parallel pass. Token input dropout / substitution against exposure bias (section 11).
    AcousticGen   OT-CFM (Lipman et al. 2023): x0 ~ N(0, I), x1 = standardised DAC latent of the target,
                  x_t = (1 - t) x0 + t x1, v(x_t, t | q, C, F_mix) regresses x1 - x0. DiT blocks (adaLN-zero on t);
                  the conditioning (token embedding + C + F_mix) is added frame by frame at the input.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

BOS, MASK = C.N_CLUSTERS, C.N_CLUSTERS + 1


def sinusoid(x, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device).float() / half)
    a = x.float()[..., None] * freqs
    return torch.cat([a.sin(), a.cos()], -1)


class CondProj(nn.Module):
    """(C, F_mix) (B, T, SSL_DIM) each -> (B, T, d) frame conditioning."""

    def __init__(self, d):
        super().__init__()
        self.c = nn.Sequential(nn.LayerNorm(C.SSL_DIM), nn.Linear(C.SSL_DIM, d))
        self.m = nn.Sequential(nn.LayerNorm(C.SSL_DIM), nn.Linear(C.SSL_DIM, d))

    def forward(self, c, fmix):
        T = c.shape[1]
        return self.c(c) + self.m(fmix) + sinusoid(torch.arange(T, device=c.device), self.c[1].out_features)[None]


def augment_tokens(q, mask_p, corrupt_p):
    r = torch.rand(q.shape, device=q.device)
    q = torch.where(r < corrupt_p, torch.randint_like(q, C.N_CLUSTERS), q)
    return torch.where(r > 1 - mask_p, torch.full_like(q, MASK), q)


# ================================================================ semantic stage (eq. 9)
class SemanticGen(nn.Module):
    def __init__(self, mode=C.SEM_MODE):
        super().__init__()
        d, H = C.D_GEN, C.GEN_HEADS
        self.mode = mode
        self.cond = CondProj(d)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, H, 4 * d, C.GEN_DROPOUT, batch_first=True, norm_first=True),
            C.SEM_ENC_LAYERS, enable_nested_tensor=False)
        self.tok = nn.Embedding(C.N_CLUSTERS + 2, d)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, H, 4 * d, C.GEN_DROPOUT, batch_first=True, norm_first=True),
            C.SEM_DEC_LAYERS)
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, C.N_CLUSTERS)

    def memory(self, c, fmix):
        return self.enc(self.cond(c, fmix))

    def logits(self, mem, prev):
        """mem (B, T, d); prev (B, t) input tokens (prev[:, j] = q[j - 1], BOS first) -> (B, t, N_CLUSTERS)."""
        t = prev.shape[1]
        x = self.tok(prev) + mem[:, :t]
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device, dtype=x.dtype) \
            if self.mode == "ar" else None
        return self.out(self.norm(self.dec(x, mem, tgt_mask=mask, tgt_is_causal=self.mode == "ar")))

    def loss(self, c, fmix, q, augment=True):
        """L_sem = - sum_t log p(q_t | q_<t, C, F_mix), mean over frames; also token accuracy."""
        mem = self.memory(c, fmix)
        if self.mode == "ar":
            prev = torch.cat([torch.full_like(q[:, :1], BOS), q[:, :-1]], 1)
            if augment:
                prev = torch.cat([prev[:, :1], augment_tokens(prev[:, 1:], C.TOKEN_MASK_P, C.TOKEN_CORRUPT_P)], 1)
        else:
            prev = torch.full_like(q, MASK)
        lg = self.logits(mem, prev)
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), q.reshape(-1))
        return loss, (lg.argmax(-1) == q).float().mean().item()

    @torch.no_grad()
    def sample(self, c, fmix, temp=C.SEM_TEMP, topk=C.SEM_TOPK, generator=None):
        mem = self.memory(c, fmix)
        B, T = mem.shape[:2]
        if self.mode == "nar":
            return self.logits(mem, torch.full((B, T), MASK, device=mem.device)).argmax(-1)
        seq = torch.full((B, 1), BOS, device=mem.device, dtype=torch.long)
        for _ in range(T):
            lg = self.logits(mem, seq)[:, -1].float() / max(temp, 1e-4)
            if topk:
                kth = lg.topk(topk, -1).values[:, -1:]
                lg = lg.masked_fill(lg < kth, -float("inf"))
            nxt = torch.multinomial(torch.softmax(lg, -1), 1, generator=generator) if temp > 0 else lg.argmax(-1, True)
            seq = torch.cat([seq, nxt], 1)
        return seq[:, 1:]


# ================================================================ acoustic stage (eq. 10)
class Block(nn.Module):
    """Pre-norm transformer block with adaLN-zero modulation by the flow time (as src/switch_tse)."""

    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=C.GEN_DROPOUT)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(C.GEN_DROPOUT), nn.Linear(4 * d, d))
        self.mod = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, cond):
        s1, b1, g1, s2, b2, g2 = self.mod(F.silu(cond))[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class AcousticGen(nn.Module):
    def __init__(self):
        super().__init__()
        d = C.D_GEN
        self.cond = CondProj(d)
        self.tok = nn.Embedding(C.N_CLUSTERS + 2, d)
        self.x_in = nn.Linear(C.LATENT_DIM, d)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, C.GEN_HEADS) for _ in range(C.AC_BLOCKS))
        self.n_out = nn.LayerNorm(d, elementwise_affine=False)
        self.mod_out = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, C.LATENT_DIM)
        for lin in (self.mod_out, self.out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, xt, t, q, c, fmix):
        """xt (B, T, LATENT_DIM), t (B,), q (B, T) tokens, c / fmix (B, T, SSL_DIM) -> velocity (B, T, LATENT_DIM)."""
        cond_t = self.t_mlp(sinusoid(t * 1000, 256))
        x = self.x_in(xt) + self.cond(c, fmix) + self.tok(q)
        for blk in self.blocks:
            x = blk(x, cond_t)
        s, b = self.mod_out(F.silu(cond_t))[:, None].chunk(2, -1)
        return self.out(self.n_out(x) * (1 + s) + b)

    def loss(self, x1, q, c, fmix, augment=True):
        """L_flow = E || v(x_t, t | q, C, F_mix) - (x1 - x0) ||^2."""
        if augment:
            q = augment_tokens(q, C.TOKEN_MASK_P, C.TOKEN_CORRUPT_P)
        t = torch.rand(x1.shape[0], device=x1.device)
        x0 = torch.randn_like(x1)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        return F.mse_loss(self(xt, t, q, c, fmix).float(), (x1 - x0).float())

    @torch.no_grad()
    def sample(self, q, c, fmix, steps=C.FLOW_STEPS, generator=None):
        B, T = q.shape
        x = torch.randn((B, T, C.LATENT_DIM), device=q.device, generator=generator)
        for k in range(steps):
            t = torch.full((B,), k / steps, device=q.device)
            x = x + self(x, t, q, c, fmix) / steps
        return x
