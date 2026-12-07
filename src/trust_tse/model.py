"""Models of trust_tse (paper: Shin et al., arXiv 2606.24164, supplement A.1; extractor = NeuroHeed's DPRNN).

  EEGEncoder   F_theta  Table S1: 1x1 conv 62 -> 48, 4 x [depthwise conv k=15, dilation 1/2/4/8, right-only pad,
                        GroupNorm, SiLU, 1x1 conv, dropout 0.15, skip]                          (B,62,T) -> (B,48,T)
  AudioEncoder H_psi    Table S2: 3 x Conv2d-GroupNorm-GELU-MaxPool(2,1) -> mean over mel -> 2 x dilated residual
                        Conv1d block -> Linear-GELU-LayerNorm                                    (B,80,Ta) -> (B,48,Ta)
  Extractor    G_phi    Conv1d(k=20, stride 10) -> DPRNN (BLSTM intra / inter, chunk 100) -> gated mask -> ConvTranspose1d;
                        the EEG embedding is interpolated to the frame rate and concatenated (1x1 projection) before
                        the DPRNN and after every block (supplement A.1)
  Net                   F_theta + G_phi: (mixture, EEG) -> (estimate, z)
Losses: si_sdr (negative of it is the training loss), sim / nce_loss (Eq. 1, 2), confidence (Eq. 3, 4).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

import config as C


# ============================================================================ encoders
class EEGEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, k = cfg.eeg_dim, cfg.eeg_kernel
        self.proj = nn.Conv1d(C.N_CH, d, 1)
        self.dil = (1, 2, 4, 8)
        self.k = k
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(
            dw=nn.Conv1d(d, d, k, dilation=dl, groups=d), norm=nn.GroupNorm(1, d), pw=nn.Conv1d(d, d, 1),
            drop=nn.Dropout(cfg.eeg_dropout))) for dl in self.dil)

    def forward(self, eeg):
        x = self.proj(eeg)
        for dl, b in zip(self.dil, self.blocks):
            y = b["dw"](F.pad(x, (0, dl * (self.k - 1))))             # right-only padding: output t sees input t .. t + d(k-1)
            x = x + b["drop"](b["pw"](F.silu(b["norm"](y))))
        return x


class AudioEncoder(nn.Module):
    def __init__(self, dim=48, mel_bins=80):
        super().__init__()
        layers, cin = [], 1
        for c in (32, 64, 128):
            layers += [nn.Conv2d(cin, c, 3, padding=1), nn.GroupNorm(c // 4, c), nn.GELU(), nn.MaxPool2d((2, 1))]
            cin = c
        self.spectral = nn.Sequential(*layers)
        self.temporal = nn.ModuleList(nn.Sequential(
            nn.Conv1d(128, 128, 5, dilation=d, padding=2 * d), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 128, 1), nn.BatchNorm1d(128)) for d in (1, 2))
        self.out = nn.Sequential(nn.Linear(128, dim), nn.GELU(), nn.LayerNorm(dim))

    def forward(self, mel):
        x = self.spectral(mel[:, None]).mean(dim=2)
        for block in self.temporal:
            x = F.gelu(x + block(x))
        return self.out(x.transpose(1, 2)).transpose(1, 2)


class MelFront(nn.Module):
    """Waveform (B, T) @ 8 kHz -> log-mel (B, 80, T/80 + 1): 25 ms window, 10 ms hop, nfft 200, dB (80 dB range),
    after scaling each source to unit RMS so that the level differences of the released files are no cue."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(C.SR, 200, 200, 80, n_mels=80, power=2.0)

    @torch.no_grad()
    def forward(self, wav):
        with torch.autocast("cuda", enabled=False):
            wav = wav.float()
            wav = wav / (wav.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
            db = 10 * torch.log10(self.mel(wav).clamp_min(1e-10))
            db = torch.maximum(db, db.amax((1, 2), keepdim=True) - 80.0)
            return (db + 40.0) / 20.0


# ============================================================================ extractor (DPRNN)
def segment(x, K):
    """(B,C,L) -> (B,C,K,S): chunks of K frames with 50 % overlap; returns the padding needed to undo it."""
    P = K // 2
    gap = K - (P + x.shape[-1] % K) % K
    seg = F.pad(x, (P, P + gap)).unfold(2, K, P)
    return seg.permute(0, 1, 3, 2).contiguous(), gap


def overlap_add(x, L, gap, K):
    B, Ch, _, S = x.shape
    P = K // 2
    out = F.fold(x.reshape(B, Ch * K, S), (1, L + gap + 2 * P), (1, K), stride=(1, P)).squeeze(2)
    return out[..., P:P + L]


class DPRNNBlock(nn.Module):
    def __init__(self, N, H):
        super().__init__()
        self.intra, self.inter = (nn.LSTM(N, H, batch_first=True, bidirectional=True) for _ in range(2))
        self.intra_fc, self.inter_fc = nn.Linear(2 * H, N), nn.Linear(2 * H, N)
        self.intra_norm, self.inter_norm = nn.GroupNorm(1, N), nn.GroupNorm(1, N)

    def forward(self, x):                                              # (B,N,K,S)
        B, N, K, S = x.shape
        y = self.intra_fc(self.intra(x.permute(0, 3, 2, 1).reshape(B * S, K, N))[0])
        x = x + self.intra_norm(y.reshape(B, S, K, N).permute(0, 3, 2, 1))
        y = self.inter_fc(self.inter(x.permute(0, 2, 3, 1).reshape(B * K, S, N))[0])
        return x + self.inter_norm(y.reshape(B, K, S, N).permute(0, 3, 1, 2))


class Extractor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        N, D, self.K = cfg.enc_dim, cfg.eeg_dim, cfg.chunk
        pad = cfg.enc_kernel // 2 - cfg.enc_stride // 2
        self.enc = nn.Conv1d(1, N, cfg.enc_kernel, stride=cfg.enc_stride, padding=pad)
        self.norm, self.bott, self.cond_in = nn.GroupNorm(1, N), nn.Conv1d(N, N, 1), nn.Conv1d(N + D, N, 1)
        self.blocks = nn.ModuleList(DPRNNBlock(N, cfg.hidden) for _ in range(cfg.blocks))
        self.cond = nn.ModuleList(nn.Conv2d(N + D, N, 1) for _ in range(cfg.blocks))
        self.out = nn.Sequential(nn.PReLU(), nn.Conv2d(N, N, 1))
        self.g_t, self.g_s, self.mask = nn.Conv1d(N, N, 1), nn.Conv1d(N, N, 1), nn.Conv1d(N, N, 1)
        self.dec = nn.ConvTranspose1d(N, 1, cfg.enc_kernel, stride=cfg.enc_stride, padding=pad)

    def forward(self, mix, z):
        f = F.relu(self.enc(mix[:, None]))                             # (B,N,L)
        L = f.shape[-1]
        zi = F.interpolate(z, size=L, mode="linear", align_corners=False)
        x = self.cond_in(torch.cat([self.bott(self.norm(f)), zi], 1))
        seg, gap = segment(x, self.K)
        zseg, _ = segment(zi, self.K)
        for blk, c in zip(self.blocks, self.cond):
            seg = c(torch.cat([blk(seg), zseg], 1))
        y = overlap_add(self.out(seg), L, gap, self.K)
        m = F.relu(self.mask(torch.tanh(self.g_t(y)) * torch.sigmoid(self.g_s(y))))
        return self.dec(f * m).squeeze(1)


class Net(nn.Module):
    """F_theta + G_phi. freeze_eeg() = TRUST stage 2 (the encoder stays in eval mode: no dropout, no norm updates)."""

    def __init__(self, cfg):
        super().__init__()
        self.eeg_enc, self.ext, self.frozen = EEGEncoder(cfg), Extractor(cfg), False

    def freeze_eeg(self):
        self.frozen = True
        self.eeg_enc.requires_grad_(False)
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.eeg_enc.eval()
        return self

    def forward(self, mix, eeg):
        z = self.eeg_enc(eeg)
        scale = mix.float().std(-1, keepdim=True) + 1e-8               # the loss is scale invariant; this only conditions the input
        return self.ext(mix / scale, z), z


# ============================================================================ losses / scores
def si_sdr(est, ref, eps=1e-8):
    est, ref = est.float(), ref.float()
    est, ref = est - est.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True)
    target = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10(target.pow(2).sum(-1) + eps) - 10 * torch.log10((est - target).pow(2).sum(-1) + eps)


def sim(z, a):
    """Eq. 1: cosine similarity averaged over time. z (B,D,T); a (B,D,Ta) is linearly resampled to T; a (B,K,D,Ta) -> (B,K)."""
    z, t = z.float(), z.shape[-1]
    if a.dim() == 4:
        b, k = a.shape[:2]
        a = F.interpolate(a.float().flatten(0, 1), size=t, mode="linear", align_corners=False).view(b, k, -1, t)
        return (F.normalize(z, dim=1)[:, None] * F.normalize(a, dim=2)).sum(2).mean(-1)
    a = F.interpolate(a.float(), size=t, mode="linear", align_corners=False)
    return (F.normalize(z, dim=1) * F.normalize(a, dim=1)).sum(1).mean(-1)


def nce_loss(z, a_pos, a_neg, tau):
    logits = torch.cat([sim(z, a_pos)[:, None], sim(z, a_neg)], 1) / tau
    return F.cross_entropy(logits, torch.zeros(len(z), dtype=torch.long, device=z.device))


def confidence(delta, kappa):
    return torch.tanh(kappa * delta)                                   # Eq. 4: w in [-1, 1]
