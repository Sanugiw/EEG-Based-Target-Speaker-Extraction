"""NeuroDAC-Flow models: frozen DAC, the two-lane generator (flow matching on DAC latents) and the two-voice cleaner.

Generator (Docs/NeuroDAC_Flow_extractor_design.pdf, section 5)
  lanes     lane A and lane B each build one voice of the mono mixture; they share all weights. Each lane gets its
            noisy guess x_t^k (standardised DAC latents, 200 x 1024 per 4 s), the mixture latent, the flow time t,
            and its voice memory: a photo (ECAPA, 192-d) and a bank (up to 8 s of that voice's DAC latents)
  flow      x0 = z_mix + SIGMA0 * noise (starts AT the mixture), x1 = the voice's latent, x_t = (1 - t) x0 + t x1;
            the network predicts the direction x1 - x0; sampling = N_STEPS Euler steps
  block     switch_tse's block (time self-attention + MLP, adaLN-zero from t and the photo) with two new sub-layers
            in between: cross-lane attention (each frame looks at the other lane within +-0.5 s) and memory attention
            (each frame looks at its own voice bank). Their adaLN gates start at zero, so at initialisation every lane
            is switch_tse's single-voice generator (init_from_switch_tse loads its weights, C.INIT_CANDIDATES).
Cleaner (section 6)
  a mask for voice A on the mixture's STFT from the two decoded voices (starts at the fixed |A| / (|A| + |B|) mask
  and learns a complex correction); voice B = mixture - voice A, so the two outputs always add up to the mixture.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ================================================================ codec (from switch_tse/model.py)
def si_sdr(est, ref, eps=1e-8):
    """(..., T) -> (...) scale-invariant SDR in dB."""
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
        """Decoder group delay in samples (decode(encode(x)) comes back shifted)."""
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

    def _align(self, y, length):
        y = F.pad(y, (self.delay, 0)) if self.delay > 0 else y[:, -self.delay:]
        return F.pad(y[:, :length], (0, max(0, length - y.shape[-1])))

    @torch.no_grad()
    def decode(self, z, length):                                # (B, 1024, T) -> (B, length)
        return self._align(self._decode_raw(z), length)

    def decode_grad(self, z, length):                           # differentiable w.r.t. z (straight-through RVQ)
        return self._align(self._decode_raw(z), length)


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


class MultiResMel(nn.Module):
    def __init__(self):
        super().__init__()
        import torchaudio
        self.specs = nn.ModuleList(torchaudio.transforms.MelSpectrogram(C.SR, n_fft=n, hop_length=n // 4, n_mels=m,
                                                                        power=1.0) for n, m in C.REFINE_MEL)

    def forward(self, est, ref):
        return sum(F.l1_loss(torch.log(s(est.float()).clamp_min(1e-5)), torch.log(s(ref.float()).clamp_min(1e-5)))
                   for s in self.specs) / len(self.specs)


# ================================================================ generator
def sinusoid(x, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device).float() / half)
    a = x.float()[..., None] * freqs
    return torch.cat([a.sin(), a.cos()], -1)


class DSBlock(nn.Module):
    """switch_tse's adaLN-zero block (n1, attn, n2, mlp, mod: same names, so its weights load) + cross-lane and memory
    attention (n3, xattn, n4, nm, mattn, mod2: new, gates start at zero)."""

    def __init__(self, d, heads):
        super().__init__()
        ln = lambda: nn.LayerNorm(d, elementwise_affine=False)
        self.n1, self.n2, self.n3, self.n4 = ln(), ln(), ln(), ln()
        self.nm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=C.DROPOUT)
        self.xattn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=C.DROPOUT)
        self.mattn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=C.DROPOUT)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(C.DROPOUT), nn.Linear(4 * d, d))
        self.mod, self.mod2 = nn.Linear(d, 6 * d), nn.Linear(d, 6 * d)
        for lin in (self.mod, self.mod2):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, cond, mem, pad, band):
        """x (2B, T, d) lanes interleaved [b0 A, b0 B, b1 A, ...]; cond (2B, d); mem (2B, M + 1, d); pad (2B, M + 1)."""
        s1, b1, g1, s2, b2, g2 = self.mod(F.silu(cond))[:, None].chunk(6, -1)
        s3, b3, g3, s4, b4, g4 = self.mod2(F.silu(cond))[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        T, d = x.shape[1:]
        other = x.view(-1, 2, T, d).flip(1).reshape(-1, T, d)
        kv = self.n3(other)
        x = x + g3 * self.xattn(self.n3(x) * (1 + s3) + b3, kv, kv, attn_mask=band, need_weights=False)[0]
        m = self.nm(mem)
        x = x + g4 * self.mattn(self.n4(x) * (1 + s4) + b4, m, m, key_padding_mask=pad, need_weights=False)[0]
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class Generator(nn.Module):
    def __init__(self, hidden=C.HIDDEN, heads=C.HEADS, blocks=C.BLOCKS):
        super().__init__()
        d = self.d = hidden
        self.inp = nn.Linear(2 * C.LATENT_DIM, d)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.c_mlp = nn.Sequential(nn.Linear(C.EMB_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.null_c = nn.Parameter(torch.zeros(C.EMB_DIM))
        self.mem_proj = nn.Linear(C.LATENT_DIM, d)
        self.mem_null = nn.Parameter(torch.zeros(1, 1, d))        # always visible: attention is never empty
        self.blocks = nn.ModuleList(DSBlock(d, heads) for _ in range(blocks))
        self.n_out = nn.LayerNorm(d, elementwise_affine=False)
        self.mod_out = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, C.LATENT_DIM)
        for lin in (self.mod_out, self.out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        idx = torch.arange(C.WIN_F)
        self.register_buffer("band", (idx[:, None] - idx[None]).abs() > C.XBAND_F, persistent=False)

    def forward(self, xt, z_mix, t, c, has_c, bank, blen):
        """xt (B, 2, T, D); z_mix (B, T, D); t (B,); c (B, 2, 192); has_c (B,) bool; bank (B, 2, M, D) standardised
        latents; blen (B, 2) valid bank frames -> direction (B, 2, T, D)."""
        B, _, T, D = xt.shape
        h = self.inp(torch.cat([xt, z_mix[:, None].expand(B, 2, T, D)], -1)).reshape(2 * B, T, self.d)
        h = h + sinusoid(torch.arange(T, device=xt.device), self.d)[None]
        hc = has_c[:, None].expand(B, 2).reshape(-1)
        cc = c.reshape(2 * B, -1)
        cc = torch.where(hc[:, None], cc, self.null_c.expand_as(cc))
        cond = self.t_mlp(sinusoid(t * 1000, 256)).repeat_interleave(2, 0) + self.c_mlp(cc)
        M = bank.shape[2]
        mem = torch.cat([self.mem_null.expand(2 * B, 1, self.d),
                         self.mem_proj(bank.reshape(2 * B, M, D).to(h.dtype))], 1)
        lens = torch.where(hc, blen.reshape(-1), torch.zeros_like(blen.reshape(-1)))
        pad = torch.arange(M + 1, device=xt.device)[None] > lens[:, None]
        band = self.band[:T, :T]
        for blk in self.blocks:
            h = blk(h, cond, mem, pad, band)
        s, b = self.mod_out(F.silu(cond))[:, None].chunk(2, -1)
        return self.out(self.n_out(h) * (1 + s) + b).view(B, 2, T, D)


def build_generator(tiny=False):
    return Generator(128, 4, 2) if tiny else Generator()


def init_from_switch_tse(gen):
    """Load the first available switch_tse v2 generator (C.INIT_CANDIDATES) into the shared lane weights: every tensor
    whose name and shape match. -> names of the parameters that were not loaded (trained with LR_NEW).
    If the photo projection (c_mlp) is not loaded (memgen_best.pt replaced it with a DAC-latent pooling), its last
    layer starts at zero, so the photo starts neutral and is learned."""
    own = gen.state_dict()
    path = next((p for p in C.INIT_CANDIDATES if p.exists()), None)
    if path is None:
        print("[init] no switch_tse generator found: training from scratch", flush=True)
        return {n for n, _ in gen.named_parameters()}
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    load = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    gen.load_state_dict(load, strict=False)
    new = {n for n, _ in gen.named_parameters() if n not in load}
    if "c_mlp.2.weight" in new:
        nn.init.zeros_(gen.c_mlp[2].weight)
        nn.init.zeros_(gen.c_mlp[2].bias)
    print(f"[init] {path}: {len(load)} of {len(sd)} tensors loaded; not loaded here: "
          f"{sorted({k.split('.')[0] + ('.' + k.split('.')[2] if k.startswith('blocks') else '') for k in new})}",
          flush=True)
    return new


def load_generator(path=None, device="cpu"):
    path = path or C.CKPT_DIR / "gen_best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    gen = build_generator()
    gen.load_state_dict(ck["model"])
    print(f"[ckpt] {path.name}: epoch {ck.get('epoch', '?')}, val SI-SDR {ck.get('best', float('nan')):+.2f} dB")
    return gen.to(device).eval()


# ================================================================ losses and sampling
def gen_losses(gen, dac, norm, mel, b, z_mix, z_tgt, wave=True):
    """Flow loss (both lanes) + sound loss (decoded one-step estimate vs the voice) + "adds up" loss (decoded A + B
    vs the mixture), the last two on a random 1 s chunk of the items with t >= WAVE_T_MIN. -> (flow, wave, mc)."""
    B, _, T, D = z_tgt.shape
    t = torch.rand(B, device=z_mix.device)
    x0 = z_mix[:, None] + C.SIGMA0 * torch.randn_like(z_tgt)
    tt = t[:, None, None, None]
    xt = (1 - tt) * x0 + tt * z_tgt
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = gen(xt, z_mix, t, b["c"], b["has_c"], b["bank"], b["blen"])
    flow = F.mse_loss(v.float(), z_tgt - x0)
    zero = flow * 0
    sel = t >= C.WAVE_T_MIN
    if not wave or not sel.any():
        return flow, zero, zero
    L = int(C.WAVE_CHUNK_S * C.CODEC_RATE)
    a = int(torch.randint(0, T - L + 1, (1,)))
    x1 = (xt + (1 - tt) * v.float())[sel, :, a:a + L]                     # (n, 2, L, D)
    n = x1.shape[0]
    y = dac.decode_grad(norm.inverse(x1.reshape(2 * n, L, D)), L * C.HOP).view(n, 2, -1)
    ref = b["tgt"][sel][..., a * C.HOP:(a + L) * C.HOP]
    wav = mel(y.flatten(0, 1), ref.flatten(0, 1)) + C.WAVE_SISDR_W * (-si_sdr(y, ref).clamp(max=30).mean())
    keep = b["has_c"][sel]
    mc = mel(y[keep].sum(1), b["mix"][sel][keep][..., a * C.HOP:(a + L) * C.HOP]) if keep.any() else zero
    return flow, wav, mc


@torch.no_grad()
def sample(gen, z_mix, c, has_c, bank, blen, steps=None, generator=None):
    """Euler integration from the noisy mixture, both lanes together (guidance w = 1). -> (B, 2, T, D)."""
    steps = steps or C.N_STEPS
    B, T, D = z_mix.shape
    x = z_mix[:, None] + C.SIGMA0 * torch.randn((B, 2, T, D), device=z_mix.device, generator=generator)
    for k in range(steps):
        t = torch.full((B,), k / steps, device=z_mix.device)
        x = x + gen(x, z_mix, t, c, has_c, bank, blen).float() / steps
    return x


# ================================================================ cleaner
def stft(x):
    return torch.stft(x, C.PF_NFFT, C.PF_HOP, window=torch.hann_window(C.PF_NFFT, device=x.device), return_complex=True)


def istft(X, n):
    return torch.istft(X, C.PF_NFFT, C.PF_HOP, window=torch.hann_window(C.PF_NFFT, device=X.device), length=n)


def postfilter2(mix, a, b, power=1.0):
    """Fixed two-voice mask: |A|^p / (|A|^p + |B|^p) on the mixture STFT -> (a', mix - a')."""
    X, A, Bv = stft(mix.float()), stft(a.float()), stft(b.float())
    pa, pb = A.abs() ** power, Bv.abs() ** power
    ya = istft(pa / (pa + pb + 1e-8) * X, mix.shape[-1])
    return ya, mix - ya


class CBlock(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, dilation=dil, padding=dil)
        self.norm = nn.GroupNorm(8, ch)
        self.act = nn.PReLU(ch)

    def forward(self, x):
        return x + self.act(self.norm(self.conv(x)))


class Cleaner(nn.Module):
    """switch_tse's learned refiner, adapted to two voices: input per time-frequency bin = log |X|, log |A|, log |B|
    (minus the mean of log |X|), the fixed mask |A| / (|A| + |B|), the phase of A and of B relative to X (cos, sin);
    output = a complex correction of the fixed mask (zero at the start)."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Conv2d(8, C.CL_CH, 3, padding=1)
        self.blocks = nn.ModuleList(CBlock(C.CL_CH, d) for d in C.CL_DIL)
        self.out = nn.Conv2d(C.CL_CH, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, mix, a, b):
        """mix, a, b (B, N) 16 kHz -> cleaned voices (ya, yb), ya + yb = mix."""
        X, A, Bv = stft(mix.float()), stft(a.float()), stft(b.float())
        ax, aa, ab = X.abs(), A.abs(), Bv.abs()
        m1 = aa / (aa + ab + 1e-8)
        lx, la, lb = (torch.log(v + 1e-5) for v in (ax, aa, ab))
        mu = lx.mean((1, 2), keepdim=True)
        pa, pb = A * X.conj() / (aa * ax + 1e-8), Bv * X.conj() / (ab * ax + 1e-8)
        f = torch.stack([lx - mu, la - mu, lb - mu, m1, pa.real, pa.imag, pb.real, pb.imag], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=f.is_cuda):
            h = self.inp(f)
            for blk in self.blocks:
                h = blk(h)
            d = self.out(h).float()
        ya = istft(torch.complex(m1 + d[:, 0], d[:, 1]) * X, mix.shape[-1])
        return ya, mix - ya


def load_cleaner(device="cpu", path=None):
    path = path or C.CKPT_DIR / "cleaner_best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = Cleaner()
    net.load_state_dict(ck["model"])
    print(f"[ckpt] {path.name}: epoch {ck.get('epoch', '?')}, val SI-SDR {ck.get('best', float('nan')):+.2f} dB")
    return net.to(device).eval()
