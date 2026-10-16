"""FlowTSE: features, the flow-matching model (paper Sec. 3), the phase-conditioned vocoder (Sec. 3.3)
and extraction.

Target speaker extraction with a trained FlowTSE model: mixture + enrollment -> target waveform.

    mixture (24 kHz) --x g--> log mel ----------------------.
    enrollment       --RMS--> log mel --> FlowTSE ODE (NFE Euler steps, CFG, sway) --> target log mel
                                                                                           |
               waveform / g  <-- Vocos (pretrained)  or  phase-conditioned Vocos (+ mixture STFT)

Sections: FEATURES (log mel, level, STFT, pretrained Vocos) | FLOWTSE (DiT velocity network, CFM loss,
ODE sampler) | PHASE-CONDITIONED VOCODER | EXTRACTION (load checkpoints, mixture + enrollment -> waveform).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

import config as C


# ==================================================================================================
# FEATURES
# ==================================================================================================
# Mel features (Vocos / F5-TTS), level normalisation, STFT and pretrained Vocos decoding.
#
# * log mel: 24 kHz, n_fft 1024, hop 256, 100 bins, magnitude (power 1), centred frames,
#   log(clamp(mel, 1e-5)) as in F5-TTS. A window of N samples has N // 256 + 1 frames.
# * level: each mixture window is scaled to RMS TARGET_RMS and the SAME gain is applied to its target
#   and interferer (so the model sees the target at its level in the mixture); each enrollment is
#   scaled to TARGET_RMS on its own.
# * STFT: the same frames as the mel (hann window, centred), used by the phase-conditioned vocoder.

_MEL, _WIN = {}, {}


def _mel_fn(device):
    if device not in _MEL:
        _MEL[device] = torchaudio.transforms.MelSpectrogram(
            sample_rate=C.SR, n_fft=C.N_FFT, hop_length=C.HOP, n_mels=C.N_MELS, center=True,
            power=1).to(device)
    return _MEL[device]


def hann(device):
    if device not in _WIN:
        _WIN[device] = torch.hann_window(C.N_FFT, device=device)
    return _WIN[device]


def n_frames(n_samples):
    return n_samples // C.HOP + 1


@torch.autocast("cuda", enabled=False)
def log_mel(wav):
    """(B, N) float -> (B, N_MELS, N // HOP + 1) log mel."""
    return _mel_fn(wav.device)(wav.float()).clamp_min(C.MEL_CLAMP).log()


@torch.autocast("cuda", enabled=False)
def stft(wav):
    """(B, N) -> (B, N_FFT // 2 + 1, N // HOP + 1) complex, frame-aligned with log_mel."""
    return torch.stft(wav.float(), C.N_FFT, C.HOP, window=hann(wav.device), center=True, return_complex=True)


def istft(spec, n):
    return torch.istft(spec, C.N_FFT, C.HOP, window=hann(spec.device), center=True, length=n)


def rms(x, lens=None):
    """RMS over the last axis (B, N); with lens, only over the first lens[b] samples."""
    if lens is None:
        return x.pow(2).mean(-1).sqrt()
    m = torch.arange(x.shape[-1], device=x.device)[None] < lens[:, None]
    return ((x.pow(2) * m).sum(-1) / lens.clamp_min(1)).sqrt()


def level_gain(mixture):
    """(B,) gain that brings every mixture window to TARGET_RMS (silent windows are not boosted >100x)."""
    return C.TARGET_RMS / rms(mixture).clamp_min(C.TARGET_RMS / 100)


def normalise_enrollment(enr, lens):
    """Scale each enrollment (B, N) to TARGET_RMS over its valid samples; zero the padding."""
    m = torch.arange(enr.shape[-1], device=enr.device)[None] < lens[:, None]
    g = C.TARGET_RMS / rms(enr, lens).clamp_min(C.TARGET_RMS / 100)
    return enr * g[:, None] * m


# ================================================================ pretrained Vocos
def load_vocos(device):
    import warnings
    from vocos import Vocos
    with warnings.catch_warnings():                    # vocos calls torch.load without weights_only
        warnings.filterwarnings("ignore", "You are using `torch.load`", FutureWarning)
        v = Vocos.from_pretrained(C.VOCOS_SOURCE)
    return v.to(device).eval().requires_grad_(False)


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def vocos_decode(vocos, mel, n):
    """(B, N_MELS, T) log mel -> (B, n) waveform at 24 kHz with the pretrained Vocos.

    Same computation as Vocos.decode, but the inverse STFT is given the window length n, so the
    output lines up sample-for-sample with the input window.
    """
    x = vocos.backbone(mel.float())
    x = vocos.head.out(x).transpose(1, 2)
    mag, p = x.chunk(2, dim=1)
    S = torch.exp(mag).clip(max=1e2) * (torch.cos(p) + 1j * torch.sin(p))
    return istft(S, n)


# ==================================================================================================
# FLOWTSE
# ==================================================================================================
# FlowTSE: conditional flow matching on log-mel spectrograms with a DiT velocity network (paper Sec. 3).
#
# Sequence layout (paper Sec. 3.2, Fig. 1). Per example, enrollment and mixture are concatenated along
# TIME and left-padded to the batch length L:
#
#     position   | pad ... pad | enrollment x_e (t_e frames) | mixture x_m (t_m frames) |
#     cond       |      0      |        mel(enrollment)      |      mel(mixture)        |
#     x1 (data)  |      0      |        mel(enrollment)      |   mel(target talker)     |
#     x_t        |  (1 - t) x0 + t x1, x0 ~ N(0, I) over every position                  |
#
# The network sees concat(x_t, cond) per frame, predicts the velocity, and the CFM loss (Eq. 1) is
# taken over the mixture frames only (the enrollment part is "masked", Fig. 1). Left padding keeps
# the mixture at the last t_m positions of every example; rotary position embeddings are relative,
# so the padding does not change anything the network can see.
#
# Attention: mixture tokens attend to enrollment and mixture tokens; enrollment tokens attend only to
# enrollment tokens ("mixed tokens attend to the enrollment tokens, but not the other way around").
# The convolutional position embedding runs on each segment separately for the same reason, so the
# enrollment tokens never see the mixture.
#
# DiT (F5-TTS, the paper's ref. [19], with text inputs removed): input projection + convolutional
# position embedding, N blocks of [adaLN-zero(t) -> self-attention with RoPE -> adaLN-zero(t) -> FFN],
# final adaLN + linear to N_MELS. A learned segment embedding (enrollment / mixture) is added to the
# input (SEGMENT_EMB; not in the paper).
#
# Classifier-free guidance (Sec. 3.2: strength 2): per training example, the enrollment condition is
# dropped with P_DROP_ENROLL and every condition with P_DROP_ALL. At inference
# v = v_cond + cfg (v_cond - v_null), where v_null drops CFG_NULL ("enroll" or "all").

# ================================================================ building blocks
class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t, scale=1000.0):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
        e = scale * t.float()[:, None] * f[None]
        return torch.cat([e.sin(), e.cos()], -1)


class TimestepEmbedding(nn.Module):
    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.sin = SinusPositionEmbedding(freq_dim)
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(self.sin(t).to(self.mlp[0].weight.dtype))


class ConvPositionEmbedding(nn.Module):
    def __init__(self, dim, kernel=C.CONV_POS_KERNEL, groups=C.CONV_POS_GROUPS):
        super().__init__()
        self.c1 = nn.Conv1d(dim, dim, kernel, groups=groups, padding=kernel // 2)
        self.c2 = nn.Conv1d(dim, dim, kernel, groups=groups, padding=kernel // 2)

    def forward(self, x, is_enr, is_mix):
        """Conv -> Mish -> Conv -> Mish within each segment separately (masked after every layer): no
        mixture content reaches enrollment tokens, and left padding changes nothing."""
        x, out = x.transpose(1, 2), 0.0
        for seg in (is_enr, is_mix):
            m = seg[:, None].to(x.dtype)
            h = F.mish(self.c1(x * m)) * m
            out = out + F.mish(self.c2(h)) * m
        return out.transpose(1, 2)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim_head, theta=10000.0):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / theta ** (torch.arange(0, dim_head, 2).float() / dim_head),
                             persistent=False)

    def forward(self, L, device):
        f = torch.arange(L, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None]
        return f.cos(), f.sin()                                         # (L, dim_head / 2) each


def apply_rope(x, cos, sin):
    """x (B, H, L, D): rotate the (even, odd) pairs of every head dimension."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x, mask, rope):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(o.transpose(1, 2).reshape(B, L, D))


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, ff_mult, dropout):
        super().__init__()
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))    # adaLN-zero
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.GELU(approximate="tanh"), nn.Dropout(dropout),
                                nn.Linear(dim * ff_mult, dim))

    def forward(self, x, temb, mask, rope):
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(temb)[:, None].chunk(6, -1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + sc1) + sh1, mask, rope)
        return x + g2 * self.ff(self.norm2(x) * (1 + sc2) + sh2)


class DiT(nn.Module):
    """Velocity network u_theta(x_t, cond, t): (B, L, M) x 2 -> (B, L, M)."""

    def __init__(self, dim, depth, heads, ff_mult, n_mels=C.N_MELS, dropout=C.DROPOUT, segment_emb=C.SEGMENT_EMB):
        super().__init__()
        self.time = TimestepEmbedding(dim)
        self.inp = nn.Linear(2 * n_mels, dim)
        self.seg = nn.Embedding(2, dim) if segment_emb else None
        self.conv_pos = ConvPositionEmbedding(dim)
        self.rope = RotaryEmbedding(dim // heads)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, ff_mult, dropout) for _ in range(depth)])
        self.norm_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(dim, n_mels)
        for b in self.blocks:                                           # [F5] zero-init modulations / output
            nn.init.zeros_(b.mod[1].weight), nn.init.zeros_(b.mod[1].bias)
        for m in (self.norm_mod[1], self.proj_out):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x, cond, t, valid, is_enr):
        B, L, _ = x.shape
        h = self.inp(torch.cat([x, cond], -1))
        if self.seg is not None:
            h = h + self.seg((~is_enr).long())
        h = h + self.conv_pos(h, is_enr, valid & ~is_enr)
        temb = self.time(t)
        # key k is visible from query q if k is a real token and (q is not enrollment or k is enrollment)
        mask = (valid[:, None, None, :] & (~is_enr[:, None, :, None] | is_enr[:, None, None, :]))
        rope = self.rope(L, x.device)
        for b in self.blocks:
            h = b(h, temb, mask, rope)
        sc, sh = self.norm_mod(temb)[:, None].chunk(2, -1)
        return self.proj_out(self.norm_out(h) * (1 + sc) + sh)


# ================================================================ FlowTSE
def sway_times(nfe, sway, device):
    """[paper, F5] sway sampling: t <- t + s (cos(pi t / 2) - 1 + t), s < 0 puts more steps near t = 0."""
    t = torch.linspace(0, 1, nfe + 1, device=device)
    return t + sway * (torch.cos(math.pi / 2 * t) - 1 + t) if sway else t


class FlowTSE(nn.Module):
    def __init__(self, size=C.MODEL_SIZE, **kw):
        super().__init__()
        self.size = size
        self.net = DiT(**{**C.MODEL_SIZES[size], **kw})

    # ------------------------------------------------------------- layout
    @staticmethod
    def assemble(enr_mel, enr_frames, mix_mel, tgt_mel=None):
        """mels (B, M, T) -> cond, x1 (B, L, M), valid, is_enr (B, L) with the layout of the module doc."""
        B, M, Tm = mix_mel.shape
        Te = enr_mel.shape[-1]
        L = int(enr_frames.max()) + Tm
        p = torch.arange(L, device=mix_mel.device)[None]               # (1, L)
        j = p - (L - Tm - enr_frames[:, None])                         # index into the enrollment
        is_enr = (j >= 0) & (p < L - Tm)
        is_mix = (p >= L - Tm).expand(B, L)
        e = torch.gather(enr_mel.transpose(1, 2), 1, j.clamp(0, Te - 1)[..., None].expand(B, L, M))
        e = e * is_enr[..., None]
        mix = F.pad(mix_mel.transpose(1, 2), (0, 0, L - Tm, 0))
        x1 = None if tgt_mel is None else e + F.pad(tgt_mel.transpose(1, 2), (0, 0, L - Tm, 0))
        return e + mix, x1, is_enr | is_mix, is_enr

    @staticmethod
    def drop(cond, is_enr, drop_enr, drop_all):
        """Zero the enrollment condition where drop_enr (B,), every condition where drop_all (B,)."""
        keep = ~((drop_enr[:, None] & is_enr) | drop_all[:, None])
        return cond * keep[..., None]

    # ------------------------------------------------------------- training
    def loss(self, enr_mel, enr_frames, mix_mel, tgt_mel):
        """CFM loss (Eq. 1) on the mixture frames: |u_theta(x_t) - (x1 - x0)|^2, t ~ U[0, 1]."""
        cond, x1, valid, is_enr = self.assemble(enr_mel, enr_frames, mix_mel, tgt_mel)
        B, L, M = x1.shape
        u = torch.rand(B, device=x1.device)
        cond = self.drop(cond, is_enr, u < C.P_DROP_ALL + C.P_DROP_ENROLL, u < C.P_DROP_ALL)
        x0 = torch.randn_like(x1)
        t = torch.rand(B, device=x1.device)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        v = self.net(xt, cond, t, valid, is_enr)
        err = (v.float() - (x1 - x0)).pow(2)[:, L - mix_mel.shape[-1]:]
        return err.mean()

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def sample(self, enr_mel, enr_frames, mix_mel, nfe=C.NFE, cfg=C.CFG, sway=C.SWAY, cfg_null=C.CFG_NULL,
               method=C.ODE_METHOD, return_traj=False):
        """Integrate dx/dt = u_theta from x0 ~ N(0, I) at t=0 to t=1; returns the mixture part (B, M, t_m)."""
        cond, _, valid, is_enr = self.assemble(enr_mel, enr_frames, mix_mel)
        B, L, M = cond.shape
        Tm = mix_mel.shape[-1]
        if cfg:
            ones = torch.ones(B, dtype=torch.bool, device=cond.device)
            null = self.drop(cond, is_enr, ones, ones if cfg_null == "all" else ~ones)
            cond2, valid2, is_enr2 = torch.cat([cond, null]), valid.repeat(2, 1), is_enr.repeat(2, 1)

        def vel(x, t):
            tt = t.expand(B)
            if not cfg:
                return self.net(x, cond, tt, valid, is_enr).float()
            vc, vu = self.net(x.repeat(2, 1, 1), cond2, tt.repeat(2), valid2, is_enr2).float().chunk(2)
            return vc + cfg * (vc - vu)

        x = torch.randn(B, L, M, device=cond.device)
        ts, traj = sway_times(nfe, sway, cond.device), []
        for k in range(nfe):
            t0, dt = ts[k], ts[k + 1] - ts[k]
            if method == "euler":
                x = x + dt * vel(x, t0)
            elif method == "midpoint":
                x = x + dt * vel(x + dt / 2 * vel(x, t0), t0 + dt / 2)
            else:
                raise ValueError(method)
            if return_traj:
                traj.append(x[:, L - Tm:].transpose(1, 2).float().cpu())
        out = x[:, L - Tm:].transpose(1, 2).float()
        return (out, traj) if return_traj else out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ==================================================================================================
# PHASE-CONDITIONED VOCODER
# ==================================================================================================
# Phase-conditioned vocoder (paper Sec. 3.3): Vocos that also sees the complex STFT of the mixture.
#
# A mel spectrogram has no phase, so a plain vocoder invents one: the waveform sounds right but is not
# aligned with the reference (SI-SDR around -25 dB, paper Table 3). For metrics that need the true
# waveform, the vocoder is given the mixture STFT S_m, whose phase is close to the target's wherever
# the target dominates.
#
# Changes to the pretrained Vocos (charactr/vocos-mel-24khz), everything else initialised from it:
# * every ConvNeXt block is followed by CROSS-ATTENTION from the mel frames (queries) to tokens of
#   the mixture STFT (keys / values). The mixture tokens come from [log|S_m|, cos angle S_m, sin angle S_m]
#   -> Conv1d -> PV_MIX_LAYERS ConvNeXt blocks. Rotary positions on both sides and a +/- PV_XATTN_WINDOW
#   frame band let each frame find the aligned mixture frames (mel and STFT frames are the same frames).
# * the iSTFT head predicts S_p (magnitude + phase, pretrained) and, per time-frequency bin, two
#   complex coefficients alpha, beta:   S = alpha (.) S_m + beta (.) S_p   ->  iSTFT.
# Output projections of the new layers are zero-initialised and beta starts at 1, alpha at 0, so the
# untrained model is exactly the pretrained Vocos.
#
# Trained on its own (train.py --vocoder): clean target mel + mixture STFT -> target waveform, loss -SI-SDR.

N_BINS = C.N_FFT // 2 + 1


class CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, x, mem, mask, rope):
        """x (B, T, D) queries, mem (B, T, D) mixture tokens -> x + attention."""
        B, T, D = x.shape
        q = self.q(self.norm(x)).view(B, T, self.h, -1).transpose(1, 2)
        k, v = self.kv(mem).view(B, T, 2, self.h, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(apply_rope(q, *rope), apply_rope(k, *rope), v, attn_mask=mask)
        return x + self.out(o.transpose(1, 2).reshape(B, T, D))


class PhaseVocoder(nn.Module):
    def __init__(self, vocos=None, heads=C.PV_XATTN_HEADS, window=C.PV_XATTN_WINDOW, mix_layers=C.PV_MIX_LAYERS):
        super().__init__()
        from vocos.modules import ConvNeXtBlock
        if vocos is None:
            vocos = load_vocos("cpu")
        bb = vocos.backbone
        dim = bb.embed.out_channels
        inter = bb.convnext[0].pwconv1.out_features
        self.window = window
        # ---- pretrained Vocos backbone, cross-attention after every ConvNeXt block
        self.embed, self.norm, self.blocks, self.final_norm = bb.embed, bb.norm, bb.convnext, bb.final_layer_norm
        self.xattn = nn.ModuleList([CrossAttention(dim, heads) for _ in self.blocks])
        self.rope = RotaryEmbedding(dim // heads)
        # ---- mixture STFT encoder (new)
        self.mix_in = nn.Conv1d(3 * N_BINS, dim, 7, padding=3)
        self.mix_norm = nn.LayerNorm(dim, eps=1e-6)
        self.mix_blocks = nn.ModuleList([ConvNeXtBlock(dim, inter, 1 / max(1, mix_layers)) for _ in range(mix_layers)])
        self.mix_out = nn.LayerNorm(dim, eps=1e-6)
        # ---- head: pretrained magnitude / phase projection + per-bin complex alpha, beta
        self.out = vocos.head.out
        self.coef = nn.Linear(dim, 4 * N_BINS)
        nn.init.zeros_(self.coef.weight), nn.init.zeros_(self.coef.bias)
        self.requires_grad_(True)

    def encode_mixture(self, S_m):
        f = torch.cat([S_m.abs().clamp_min(1e-5).log(), torch.cos(S_m.angle()), torch.sin(S_m.angle())], 1)
        h = self.mix_norm(self.mix_in(f).transpose(1, 2)).transpose(1, 2)
        for b in self.mix_blocks:
            h = b(h)
        return self.mix_out(h.transpose(1, 2))                         # (B, T, D)

    @torch.autocast("cuda", enabled=False)
    def forward(self, mel, mixture):
        """mel (B, N_MELS, T) log mel, mixture (B, n) waveform at the same level -> (B, n) waveform."""
        n = mixture.shape[-1]
        S_m = stft(mixture)                                      # (B, F, T), same frames as mel
        T = mel.shape[-1]
        if S_m.shape[-1] != T:
            raise ValueError(f"mel has {T} frames, mixture STFT {S_m.shape[-1]}")
        mem = self.encode_mixture(S_m)
        i = torch.arange(T, device=mel.device)
        mask = (i[:, None] - i[None]).abs() <= self.window
        rope = self.rope(T, mel.device)

        x = self.embed(mel.float())
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for blk, xa in zip(self.blocks, self.xattn):
            x = blk(x)
            x = xa(x.transpose(1, 2), mem, mask, rope).transpose(1, 2)
        x = self.final_norm(x.transpose(1, 2))                         # (B, T, D)

        mag, p = self.out(x).transpose(1, 2).chunk(2, 1)
        S_p = torch.exp(mag).clip(max=1e2) * (torch.cos(p) + 1j * torch.sin(p))
        ar, ai, br, bi = self.coef(x).transpose(1, 2).chunk(4, 1)
        S = torch.complex(ar, ai) * S_m + torch.complex(1 + br, bi) * S_p
        return istft(S, n)


def load_phase_vocoder(path=C.PV_CHECKPOINT, device=C.DEVICE):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pv = PhaseVocoder(**ck.get("model_kw", {}))
    pv.load_state_dict(ck["model"])
    return pv.to(device).eval().requires_grad_(False), ck


# ==================================================================================================
# EXTRACTION
# ==================================================================================================

def load_model(path=C.CHECKPOINT, device=C.DEVICE, ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = FlowTSE(**ck.get("model_kw", {})).to(device)
    model.load_state_dict(ck["model"] if not ema and "model" in ck else ck["ema"])   # best.pt keeps EMA only
    model.eval()
    return model, ck


def load_vocoder(kind="vocos", device=C.DEVICE, path=C.PV_CHECKPOINT):
    """'vocos': pretrained Vocos; 'phase': the phase-conditioned vocoder of train.py --vocoder."""
    if kind == "vocos":
        return load_vocos(device)
    if kind == "phase":
        return load_phase_vocoder(path, device)[0]
    raise ValueError(kind)


def vocode(vocoder, kind, mel, mixture):
    """mel (B, M, T), mixture (B, n) at the mel's level -> (B, n) waveform."""
    if kind == "vocos":
        return vocos_decode(vocoder, mel, mixture.shape[-1])
    with torch.no_grad():
        return vocoder(mel, mixture)


def prepare(mixture, enr, enr_len, device):
    """Level-normalise and compute mels. Returns (mix_n, gain, mix_mel, enr_mel, enr_frames)."""
    mix = mixture.to(device).float()
    g = level_gain(mix)
    mix_n = mix * g[:, None]
    lens = enr_len.to(device)
    enr_n = normalise_enrollment(enr.to(device).float(), lens)
    return mix_n, g, log_mel(mix_n), log_mel(enr_n), n_frames(lens)


@torch.no_grad()
def extract(model, mixture, enr, enr_len, vocoder=None, kind="vocos", nfe=C.NFE, cfg=C.CFG, sway=C.SWAY,
            cfg_null=C.CFG_NULL, method=C.ODE_METHOD, batch=32, return_mel=False, return_traj=False):
    """mixture (B, N) at 24 kHz, enr (B, Ne) zero-padded, enr_len (B,) -> estimated target (B, N) on CPU.

    With return_mel also the generated log mels (B, M, T); with return_traj the ODE trajectory of the
    first batch. vocoder=None returns only the mels.
    """
    dev = next(model.parameters()).device
    outs, mels, traj = [], [], None
    for i in range(0, mixture.shape[0], batch):
        mix_n, g, mix_mel, enr_mel, enr_frames = prepare(mixture[i:i + batch], enr[i:i + batch],
                                                         enr_len[i:i + batch], dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=C.AMP and dev.type == "cuda"):
            res = model.sample(enr_mel, enr_frames, mix_mel, nfe=nfe, cfg=cfg, sway=sway, cfg_null=cfg_null,
                               method=method, return_traj=return_traj and traj is None)
        mel = res[0] if isinstance(res, tuple) else res
        if isinstance(res, tuple):
            traj = res[1]
        if return_mel:
            mels.append(mel.cpu())
        if vocoder is not None:
            outs.append((vocode(vocoder, kind, mel, mix_n) / g[:, None]).cpu())
    out = [torch.cat(outs) if outs else None]
    if return_mel:
        out.append(torch.cat(mels))
    if return_traj:
        out.append(traj)
    return out[0] if len(out) == 1 else tuple(out)
