"""Audio front-end: separator (spec eq. 1), frozen SSL encoder (eq. 2), k-means tokenizer, frozen DAC codec (eq. 11).

    Separator   Conv-TasNet (Luo & Mesgarani 2019), 16 kHz, permutation-invariant SI-SDR training (Stage 0)
    SSL         frozen XLS-R-53 (or WavLM), all 25 hidden states at 50 Hz; LayerMix = learned weighted sum of layers
    Tokenizer   k-means of one SSL layer (fitted by data.py on clean train speech) -> semantic token ids
    Codec       frozen DAC 16 kHz: continuous 1024-d latent at 50 Hz, quantised + decoded back to audio
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


def si_sdr(est, ref, eps=1e-8):
    """(..., N) -> (...) scale-invariant SDR in dB (torch)."""
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    s = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10((s.pow(2).sum(-1) + eps) / ((est - s).pow(2).sum(-1) + eps))


def pit_si_sdr(est, a, b):
    """est (B, 2, N), references a, b (B, N) -> loss (negative best-permutation SI-SDR), perm (B,) 0 = (a, b)."""
    p0 = (si_sdr(est[:, 0], a) + si_sdr(est[:, 1], b)) / 2
    p1 = (si_sdr(est[:, 0], b) + si_sdr(est[:, 1], a)) / 2
    best = torch.maximum(p0, p1)
    return -best.mean(), (p1 > p0).long()


# ================================================================ separator
class TCNBlock(nn.Module):
    def __init__(self, b, h, p, dilation):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(b, h, 1), nn.PReLU(), nn.GroupNorm(1, h),
                                 nn.Conv1d(h, h, p, dilation=dilation, padding=dilation * (p - 1) // 2, groups=h),
                                 nn.PReLU(), nn.GroupNorm(1, h))
        self.res, self.skip = nn.Conv1d(h, b, 1), nn.Conv1d(h, b, 1)

    def forward(self, x):
        y = self.net(x)
        return x + self.res(y), self.skip(y)


class ConvTasNet(nn.Module):
    """Non-causal Conv-TasNet, 2 outputs. (B, N) -> (B, 2, N)."""

    def __init__(self):
        super().__init__()
        N, L, B, H, P, X, R = C.SEP_N, C.SEP_L, C.SEP_B, C.SEP_H, C.SEP_P, C.SEP_X, C.SEP_R
        self.L = L
        self.enc = nn.Conv1d(1, N, L, stride=L // 2, bias=False)
        self.norm, self.bottleneck = nn.GroupNorm(1, N), nn.Conv1d(N, B, 1)
        self.blocks = nn.ModuleList(TCNBlock(B, H, P, 2 ** x) for _ in range(R) for x in range(X))
        self.mask = nn.Sequential(nn.PReLU(), nn.Conv1d(B, 2 * N, 1))
        self.dec = nn.ConvTranspose1d(N, 1, L, stride=L // 2, bias=False)

    def forward(self, mix):
        n = mix.shape[-1]
        pad = (-(n - self.L) % (self.L // 2)) if n > self.L else self.L - n
        x = F.pad(mix, (0, pad))[:, None]
        w = F.relu(self.enc(x))                                 # (B, N, T)
        h, skip = self.bottleneck(self.norm(w)), 0
        for blk in self.blocks:
            h, s = blk(h)
            skip = skip + s
        m = torch.sigmoid(self.mask(skip)).view(w.shape[0], 2, w.shape[1], -1)
        out = self.dec((m * w[:, None]).flatten(0, 1)).view(w.shape[0], 2, -1)
        return out[..., :n]


def load_separator(device="cpu", path=None):
    sep = ConvTasNet()
    path = path or C.CKPT_DIR / "stage0_best.pt"
    if path.exists():
        sep.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    else:
        print(f"[warn] {path} missing: separator is untrained (run train.py --stage 0)")
    return sep.to(device)


# ================================================================ SSL encoder
class FrozenSSL(nn.Module):
    """Frozen speech SSL model -> all hidden states (L, B, T, D) at 50 Hz, T = N / 320 exactly.

    The waveform is padded by 40 samples on each side so that the conv front-end (receptive field 400, stride 320)
    yields one frame per 320 samples, frame j centred on sample 320 j + 160, the same grid as the DAC latents."""

    def __init__(self, name=C.SSL_NAME, device="cpu", random_init=False):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        if random_init:                                         # self-test only: tiny random model, same interface
            cfg = AutoConfig.from_pretrained(name, local_files_only=True)
            cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size = C.SSL_LAYERS - 1, 64, 128
            cfg.num_attention_heads, cfg.num_conv_pos_embeddings = 2, 16
            self.model, self.dim = AutoModel.from_config(cfg), 64
        else:
            try:
                self.model = AutoModel.from_pretrained(name, local_files_only=True)
            except OSError:
                self.model = AutoModel.from_pretrained(name)
            self.dim = self.model.config.hidden_size
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):                                 # always eval (no dropout / masking)
        return super().train(False)

    def forward(self, wav, max_layer=None, grad=False):
        """(B, N) with N a multiple of 320 -> (L, B, N / 320, D) float16 hidden states.
        grad=True lets gradients reach the input (separator fine-tuning); the weights stay frozen."""
        T = wav.shape[-1] // C.HOP
        per = max(1, int(C.SSL_MAX_S * C.SR) // wav.shape[-1])   # clips per micro-batch (each clip stays whole)
        outs = []
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            for i in range(0, wav.shape[0], per):
                w = wav[i:i + per]
                x = (w - w.mean(-1, keepdim=True)) / (w.std(-1, keepdim=True) + 1e-5)
                x = F.pad(x, (40, 40))
                with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                    out = self.model(x, output_hidden_states=True)
                hs = out.hidden_states[:max_layer + 1] if max_layer is not None else out.hidden_states
                outs.append(torch.stack([h[:, :T] for h in hs]).half())
                del out, hs
        return torch.cat(outs, 1)


class LayerMix(nn.Module):
    """Learned weighted sum of layer-normalised SSL hidden states (SUPERB style). (L, B, T, D) -> (B, T, D)."""

    def __init__(self, n_layers=C.SSL_LAYERS):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))

    def forward(self, hs):
        hs = F.layer_norm(hs.float(), hs.shape[-1:])
        return torch.einsum("l,lbtd->btd", torch.softmax(self.w, 0), hs)


class Tokenizer(nn.Module):
    """Nearest k-means centroid of SSL layer TOKEN_LAYER -> token ids (B, T)."""

    def __init__(self, centroids=None):
        super().__init__()
        if centroids is None:
            centroids = np.load(C.CACHE_DIR / "kmeans.npy")
        self.register_buffer("cent", torch.as_tensor(centroids, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, hs):                                      # hs (L, B, T, D) or (B, T, D) of TOKEN_LAYER
        x = (hs[C.TOKEN_LAYER] if hs.dim() == 4 else hs).float()
        d = (x.pow(2).sum(-1, keepdim=True) - 2 * x @ self.cent.T + self.cent.pow(2).sum(-1))
        return d.argmin(-1)


# ================================================================ codec (from src/switch_tse/model.py)
class FrozenDAC(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        import dac
        self.device = device
        self.dac = dac.DAC.load(dac.utils.download(model_type="16khz")).to(device).eval()
        for p in self.dac.parameters():
            p.requires_grad_(False)
        self.delay = self._calibrate()

    def train(self, mode=True):
        return super().train(False)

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
    def encode(self, wav):                                      # (B, N) -> (B, 1024, N / 320)
        z = self.dac.encoder(self.dac.preprocess(wav.unsqueeze(1), C.SR))
        return z[..., :wav.shape[-1] // C.HOP]

    def _decode_raw(self, z):
        z_q, *_ = self.dac.quantizer(z, C.N_QUANTIZERS)
        return self.dac.decode(z_q).squeeze(1)

    @torch.no_grad()
    def decode(self, z, length):                                # (B, 1024, T) -> (B, length)
        y = self._decode_raw(z)
        y = F.pad(y, (self.delay, 0)) if self.delay > 0 else y[:, -self.delay:]
        return F.pad(y[:, :length], (0, max(0, length - y.shape[-1])))


class LatentNorm(nn.Module):
    """Per-channel standardisation of DAC latents (stats from data.py). (B, D, T) <-> (B, T, D)."""

    def __init__(self, stats=None):
        super().__init__()
        if stats is None:
            s = np.load(C.CACHE_DIR / "latent_stats.npz")
            stats = (s["mean"], s["std"])
        self.register_buffer("mean", torch.as_tensor(stats[0], dtype=torch.float32)[None, :, None])
        self.register_buffer("std", torch.as_tensor(stats[1], dtype=torch.float32)[None, :, None])

    def forward(self, z):
        return ((z - self.mean) / self.std).transpose(1, 2)

    def inverse(self, x):
        return x.transpose(1, 2) * self.std + self.mean
