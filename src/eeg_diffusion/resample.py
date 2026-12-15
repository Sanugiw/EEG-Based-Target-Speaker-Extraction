"""Learned causal resampler: NODE_V2 EEG latent e(t) at 64 Hz -> the mixture latent rate (DAC 16 kHz: 50 Hz).

    python resample.py          # self-test: output length, causality, gradients (~2 s, CPU)

64 Hz -> 50 Hz is a ratio of 32:25, so a plain strided conv cannot do it. The resampler has three parts:
  1. causal conv blocks at the input rate (64 Hz)
  2. a fractional-stride causal conv: output frame m reads the K input frames ending at the last input frame
     that is complete by the end of output frame m, n(m) = floor((m + 1) * fs_in / fs_out) - 1.
     The window starts at a different sub-frame offset for each m (25 phases for 64 -> 50), so a learned
     phase embedding is added to the output.
  3. causal conv blocks at the output rate (50 Hz)
Every layer only looks back, so output frame m never reads EEG after the end of audio frame m, and the
encoder can still run online in front of a streaming separator.

Alignment: a 60 s trial is 3840 EEG frames at 64 Hz -> 3000 frames at 50 Hz = 60 s * 16000 / 320 (DAC hop).
NODE_V2's `e` starts after its 2 s warm-up (EEG frame 128), which is DAC frame 100: crop the mixture latent
with `audio_offset(warmup_s)` so both start at the same time.
"""
from math import gcd

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConvBlock(nn.Module):
    """Residual causal conv: x + Dropout(Norm(GELU(Conv(left-padded x))))."""

    def __init__(self, d, kernel=5, dilation=1, dropout=0.1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(d)             # per frame, over channels only: stays causal
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                        # (B, D, T) -> (B, D, T)
        h = F.gelu(self.conv(F.pad(x, (self.pad, 0))))
        return x + self.drop(self.norm(h.transpose(1, 2)).transpose(1, 2))


class FractionalConv(nn.Module):
    """Causal conv whose stride is fs_in / fs_out (any rational ratio, down- or upsampling)."""

    def __init__(self, d_in, d_out, fs_in, fs_out, kernel=8):
        super().__init__()
        g = gcd(int(fs_in), int(fs_out))
        self.p, self.q = int(fs_in) // g, int(fs_out) // g      # 64 -> 50: p = 32 input frames per q = 25 output frames
        self.kernel = kernel
        self.weight = nn.Parameter(torch.randn(d_out, d_in, kernel) / (d_in * kernel) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.phase = nn.Embedding(self.q, d_out)                 # sub-frame offset of each output frame
        nn.init.zeros_(self.phase.weight)

    def out_len(self, t_in):
        return t_in * self.q // self.p

    def forward(self, x):                                        # (B, D_in, T_in) -> (B, D_out, T_out)
        t_out = self.out_len(x.shape[-1])
        m = torch.arange(t_out, device=x.device)
        last = (m + 1) * self.p // self.q - 1                    # last input frame complete by the end of frame m
        idx = last[:, None] - torch.arange(self.kernel - 1, -1, -1, device=x.device)   # (T_out, K), oldest first
        xp = F.pad(x, (self.kernel - 1, 0))                      # zero history before the trial
        win = xp[:, :, idx + self.kernel - 1]                    # (B, D_in, T_out, K)
        y = torch.einsum("bitk,oik->bot", win, self.weight) + self.bias[:, None]
        return y + self.phase(m % self.q).T[None]


class EEGResampler(nn.Module):
    """e(t) (B, d_in, T at fs_in) -> (B, d_out, T * fs_out / fs_in), causal."""

    def __init__(self, d_in=64, d_out=256, fs_in=64, fs_out=50, d_hidden=128, n_in=2, n_out=2, kernel=8):
        super().__init__()
        self.fs_in, self.fs_out = fs_in, fs_out
        self.inp = nn.Conv1d(d_in, d_hidden, 1)
        self.pre = nn.Sequential(*[CausalConvBlock(d_hidden, dilation=2 ** i) for i in range(n_in)])
        self.resample = FractionalConv(d_hidden, d_hidden, fs_in, fs_out, kernel)
        self.post = nn.Sequential(*[CausalConvBlock(d_hidden, dilation=2 ** i) for i in range(n_out)])
        self.out = nn.Conv1d(d_hidden, d_out, 1)

    def out_len(self, t_in):
        return self.resample.out_len(t_in)

    def forward(self, e):
        return self.out(self.post(self.resample(self.pre(self.inp(e)))))


def audio_offset(warmup_s, fs_out=50):
    """Mixture-latent frame where NODE_V2's post-warm-up `e` begins (2 s -> DAC frame 100)."""
    return int(round(warmup_s * fs_out))


def _self_test():
    torch.manual_seed(0)
    net = EEGResampler().eval()
    e = torch.randn(2, 64, 3840)                 # 60 s of NODE_V2 e(t) at 64 Hz
    y = net(e)
    assert y.shape == (2, 256, 3000), y.shape    # = 60 s of DAC frames
    print("shape  ", tuple(e.shape), "->", tuple(y.shape))

    y0 = y
    for m in (0, 99, 1234, 2998):
        n_cut = (m + 1) * 64 // 50               # first EEG frame after the end of DAC frame m
        e2 = e.clone()
        e2[:, :, n_cut:] += torch.randn_like(e2[:, :, n_cut:])
        assert torch.allclose(net(e2)[:, :, : m + 1], y0[:, :, : m + 1], atol=1e-5), m
    print("causal  output frame m unchanged when EEG after the end of frame m changes")

    net.train()
    net(e).pow(2).mean().backward()
    assert all(p.grad is not None for p in net.parameters())
    print("grads   ok;", sum(p.numel() for p in net.parameters()) / 1e3, "k parameters")
    print("offset  2 s warm-up -> DAC frame", audio_offset(2.0))


if __name__ == "__main__":
    _self_test()
