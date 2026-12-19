"""Generator of the TSE module: conditional flow matching on DAC latents, steered by the talker memory c.

  latents   frozen DAC 16 kHz encoder (continuous, 1024 x 50 Hz), standardised per channel (latent_stats.npz);
            the frozen RVQ + decoder turn the output back into audio (decoder delay compensated)
  flow      x0 = z_mix + SIGMA0 * noise (starts AT the mixture), x1 = z_target, x_t = (1 - t) x0 + t x1;
            the network predicts the velocity x1 - x0 (rectified flow / flow matching, Lipman et al. 2023)
  condition the talker memory c = the standardised DAC latents of 3 s of the talker (150 x 1024; the same codec, so
            one encoder-decoder pair), read by an attentive-statistics pooling (MemPool), and the flow time t modulate
            every block (adaptive LayerNorm, as in DiT); the mixture latent is concatenated to x_t at the input. A
            learned null vector replaces the pooled memory when the condition is dropped: the target is then the
            mixture itself
  guidance  v = v_null + w (v_c - v_null) at each sampling step (classifier-free guidance, Ho & Salimans 2022);
            w may vary per latent frame: w = 1 extracts the memory talker, w = 0 returns the mixture
  network   transformer over the 4 s window (200 frames), bidirectional inside the window; the window ends at the
            present, so streaming keeps the newest second of each window (block-causal)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ================================================================ frozen codec (from src/neurocodec/codec.py)
def si_sdr(est, ref, eps=1e-8):
    """(B, T) -> (B,) scale-invariant SDR in dB."""
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    t = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10((t.pow(2).sum(-1) + eps) / ((est - t).pow(2).sum(-1) + eps))


class FrozenDAC(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        import dac
        self.device = device
        self.dac = dac.DAC.load(dac.utils.download(model_type="16khz")).to(device).eval()
        for p in self.dac.parameters():
            p.requires_grad_(False)
        self.delay = self._calibrate()

    @torch.no_grad()
    def _calibrate(self, n=16000, span=64):
        """Decoder group delay in samples (decode(encode(x)) comes back shifted; uncorrected it costs > 10 dB)."""
        t = torch.arange(n, device=self.device).float() / C.SR
        x = (torch.sin(2 * np.pi * 220 * t) * torch.sin(2 * np.pi * 3 * t)).unsqueeze(0) * 0.3
        y = self._decode_raw(self.encode(x))
        m = min(x.shape[-1], y.shape[-1]) - span
        best = max((si_sdr(y[:, max(s, 0):max(s, 0) + m], x[:, max(-s, 0):max(-s, 0) + m]).item(), s)
                   for s in range(-span, span + 1))
        return -best[1]

    @torch.no_grad()
    def encode(self, wav):                                      # (B, N) -> (B, 1024, T)
        return self.dac.encoder(self.dac.preprocess(wav.unsqueeze(1), C.SR))

    def _decode_raw(self, z):
        z_q, *_ = self.dac.quantizer(z, C.N_QUANTIZERS)
        return self.dac.decode(z_q).squeeze(1)

    @torch.no_grad()
    def decode(self, z, length):                                # (B, 1024, T) -> (B, length)
        y = self._decode_raw(z)
        y = F.pad(y, (self.delay, 0)) if self.delay > 0 else y[:, -self.delay:]
        return F.pad(y[:, :length], (0, max(0, length - y.shape[-1])))


    def decode_grad(self, z, length):                           # differentiable w.r.t. z (the RVQ is straight-through)
        y = self._decode_raw(z)
        y = F.pad(y, (self.delay, 0)) if self.delay > 0 else y[:, -self.delay:]
        return F.pad(y[:, :length], (0, max(0, length - y.shape[-1])))


class MultiResMel(nn.Module):
    """Multi-resolution log-Mel L1 (as src/neurocodec/codec.py), for the waveform refine loss."""

    def __init__(self):
        super().__init__()
        import torchaudio
        self.specs = nn.ModuleList(torchaudio.transforms.MelSpectrogram(C.SR, n_fft=n, hop_length=n // 4, n_mels=m,
                                                                        power=1.0) for n, m in C.REFINE_MEL)

    def forward(self, est, ref):
        return sum(F.l1_loss(torch.log(s(est.float()).clamp_min(1e-5)), torch.log(s(ref.float()).clamp_min(1e-5)))
                   for s in self.specs) / len(self.specs)


def postfilter(est, mix, power=2.0):
    """Mask post-filter: est, mix (B, N) at 16 kHz -> mask(|E|, |X - E|) applied to the MIXTURE's STFT, so the output
    keeps the mixture's own phase. power 2: Wiener-like, 1: magnitude ratio. A refinement of the single estimate."""
    win = torch.hann_window(C.PF_NFFT, device=est.device)
    st = lambda x: torch.stft(x, C.PF_NFFT, C.PF_HOP, window=win, return_complex=True)
    E, X = st(est), st(mix)
    a, b = E.abs() ** power, (X - E).abs() ** power
    return torch.istft(a / (a + b + 1e-8) * X, C.PF_NFFT, C.PF_HOP, window=win, length=mix.shape[-1])


class LatentNorm(nn.Module):
    def __init__(self):
        super().__init__()
        s = np.load(C.CACHE_DIR / "latent_stats.npz")
        self.register_buffer("mean", torch.from_numpy(s["mean"])[None, :, None])
        self.register_buffer("std", torch.from_numpy(s["std"])[None, :, None])

    def forward(self, z):                                       # (B, D, T) -> (B, T, D), standardised
        return ((z - self.mean) / self.std).transpose(1, 2)

    def inverse(self, x):                                       # (B, T, D) -> (B, D, T)
        return x.transpose(1, 2) * self.std + self.mean


# ================================================================ network
def sinusoid(x, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device).float() / half)
    a = x.float()[..., None] * freqs
    return torch.cat([a.sin(), a.cos()], -1)


class Block(nn.Module):
    """Pre-norm transformer block, every norm modulated by the condition (scale, shift, gate: adaLN-zero)."""

    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=C.DROPOUT)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(C.DROPOUT), nn.Linear(4 * d, d))
        self.mod = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, cond):                                 # x (B, T, d), cond (B, d)
        s1, b1, g1, s2, b2, g2 = self.mod(F.silu(cond))[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class MemPool(nn.Module):
    """Standardised DAC latents (B, Tm, 1024) -> condition vector (B, d): attentive statistics pooling (per-frame MLP,
    attention weights over time, weighted mean and standard deviation, MLP)."""

    def __init__(self, d):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(C.LATENT_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.att = nn.Sequential(nn.Linear(d, d // 4), nn.Tanh(), nn.Linear(d // 4, 1))
        self.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, z):
        h = self.frame(z)
        a = torch.softmax(self.att(h).float(), 1)
        hf = h.float()
        mu = (a * hf).sum(1)
        sd = (a * (hf - mu[:, None]) ** 2).sum(1).clamp_min(1e-5).sqrt()
        return self.out(torch.cat([mu, sd], -1).to(h.dtype))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        d = C.HIDDEN
        self.inp = nn.Linear(2 * C.LATENT_DIM, d)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, C.HEADS) for _ in range(C.BLOCKS))
        self.n_out = nn.LayerNorm(d, elementwise_affine=False)
        self.mod_out = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, C.LATENT_DIM)
        self.pool = MemPool(d)
        self.null_p = nn.Parameter(torch.zeros(d))
        for lin in (self.mod_out, self.out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, xt, z_mix, t, mem, has_c):
        """xt, z_mix (B, T, D) standardised latents; t (B,); mem (B, Tm, D) standardised memory latents;
        has_c (B,) bool -> velocity (B, T, D)."""
        T = xt.shape[1]
        p = self.pool(mem)
        p = torch.where(has_c[:, None], p, self.null_p.to(p.dtype).expand_as(p))
        cond = self.t_mlp(sinusoid(t * 1000, 256)) + p
        pos = sinusoid(torch.arange(T, device=xt.device), C.HIDDEN)[None]
        x = self.inp(torch.cat([xt, z_mix], -1)) + pos
        for blk in self.blocks:
            x = blk(x, cond)
        s, b = self.mod_out(F.silu(cond))[:, None].chunk(2, -1)
        return self.out(self.n_out(x) * (1 + s) + b)


# ================================================================ flow matching
def flow_loss(gen, z_mix, z_tgt, c, has_c):
    """Conditional flow matching from the noisy mixture to the target (all standardised, (B, T, D))."""
    B = z_mix.shape[0]
    t = torch.rand(B, device=z_mix.device)
    x0 = z_mix + C.SIGMA0 * torch.randn_like(z_mix)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * z_tgt
    return F.mse_loss(gen(xt, z_mix, t, c, has_c), z_tgt - x0)


def refine_losses(gen, dac, norm, mel, z_mix, z_tgt, tgt_wave, c, has_c):
    """Flow-matching loss + a waveform loss on the one-step estimate x1 = x_t + (1 - t) v, decoded by the frozen DAC
    over a random REFINE_CHUNK_S chunk, for the items with t >= REFINE_T_MIN: multi-resolution Mel L1 and
    REFINE_SISDR_W * (-SI-SDR) against the target waveform. -> (flow, wave)."""
    B, T, _ = z_mix.shape
    t = torch.rand(B, device=z_mix.device)
    x0 = z_mix + C.SIGMA0 * torch.randn_like(z_mix)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * z_tgt
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = gen(xt, z_mix, t, c, has_c)
    flow = F.mse_loss(v.float(), z_tgt - x0)
    sel = t >= C.REFINE_T_MIN
    if not sel.any():
        return flow, flow * 0
    L = int(C.REFINE_CHUNK_S * C.CODEC_RATE)
    a = int(torch.randint(0, T - L + 1, (1,)))
    x1 = (xt + (1 - t[:, None, None]) * v.float())[sel, a:a + L]
    hop = C.SR // C.CODEC_RATE
    y = dac.decode_grad(norm.inverse(x1), L * hop)
    ref = tgt_wave[sel, a * hop:(a + L) * hop]
    return flow, mel(y, ref) + C.REFINE_SISDR_W * (-si_sdr(y, ref).clamp(max=30).mean())


@torch.no_grad()
def sample(gen, z_mix, c, w=1.0, steps=None, generator=None):
    """Euler integration with classifier-free guidance. w: float or (B, T) per latent frame. -> (B, T, D)."""
    steps = steps or C.N_STEPS
    B = z_mix.shape[0]
    x = z_mix + C.SIGMA0 * torch.randn(z_mix.shape, device=z_mix.device, generator=generator)
    w = torch.as_tensor(w, device=z_mix.device, dtype=x.dtype)
    w = w.view(B, -1, 1) if w.dim() == 2 else w.view(-1, 1, 1) if w.dim() == 1 else w
    yes = torch.ones(B, dtype=torch.bool, device=z_mix.device)
    for k in range(steps):
        t = torch.full((B,), k / steps, device=z_mix.device)
        v_c = gen(x, z_mix, t, c, yes)
        v_0 = gen(x, z_mix, t, c, ~yes)
        x = x + (v_0 + w * (v_c - v_0)) / steps
    return x


def load_generator(path=None, device="cpu"):
    path = path or C.CKPT_DIR / C.RF_GEN
    ck = torch.load(path, map_location="cpu", weights_only=False)
    gen = Generator()
    gen.load_state_dict(ck["model"])
    print(f"[ckpt] {path.name}: epoch {ck.get('epoch', '?')}, val SI-SDR {ck.get('best', float('nan')):+.2f} dB")
    return gen.to(device).eval()
