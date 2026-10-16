"""Complex STFT features of the paper (Eq. 4): c~ = beta |c|^alpha e^{i angle(c)}, and back.

Waveforms are normalised by the peak of the mixture (as in SGMSE+), zero-padded so the number of
frames is a multiple of FRAME_MULT, and the spectrogram is (B, 1, F_bins=128, T_frames) complex.
"""
import math

import torch

import config as C

_WINDOWS = {}


def _window(device):
    if device not in _WINDOWS:
        _WINDOWS[device] = torch.hann_window(C.N_FFT, periodic=True, device=device).sqrt()
    return _WINDOWS[device]


def padded_len(n):
    """Waveform length whose centred STFT has a multiple of FRAME_MULT frames."""
    frames = math.ceil(n / C.HOP) + 1
    frames = math.ceil(frames / C.FRAME_MULT) * C.FRAME_MULT
    return (frames - 1) * C.HOP


def pad(wav):
    """(B, N) -> (B, padded_len(N)) with zeros at the end."""
    return torch.nn.functional.pad(wav, (0, padded_len(wav.shape[-1]) - wav.shape[-1]))


def stft(wav):
    """(B, N) real -> (B, 1, 128, T) compressed complex spectrogram."""
    X = torch.stft(wav, C.N_FFT, C.HOP, window=_window(wav.device), center=True,
                   return_complex=True)
    return (C.SPEC_BETA * X.abs() ** C.SPEC_ALPHA * torch.exp(1j * X.angle())).unsqueeze(1)


def istft(spec, n):
    """(B, 1, 128, T) compressed complex spectrogram -> (B, n) waveform."""
    s = spec.squeeze(1)
    X = (s.abs() / C.SPEC_BETA) ** (1.0 / C.SPEC_ALPHA) * torch.exp(1j * s.angle())
    return torch.istft(X, C.N_FFT, C.HOP, window=_window(s.device), center=True, length=n)


def to_specs(target, mixture):
    """Waveforms (B, N) -> (x0, y, norm, N): spectrograms of target and mixture, both / max|mixture|."""
    n = target.shape[-1]
    norm = mixture.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    return stft(pad(target / norm)), stft(pad(mixture / norm)), norm, n
