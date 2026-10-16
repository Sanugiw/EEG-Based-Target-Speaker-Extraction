"""
Speech feature extraction for the two ear streams (left = wav channel 0, right = channel 1).

  w2v : wav2vec 2.0 hidden state of layer W2V_LAYER -> PCA(64) -> resampled to 128 Hz
  mel : 28-band log-Mel spectrogram (50-5000 Hz) computed directly at 128 Hz
"""

import numpy as np
from scipy import signal
from scipy.io import wavfile

from saasd_config import FS, MEL_FMAX, MEL_FMIN, N_MELS

SR = 16000


def load_wav_stereo(path):
    sr, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float32)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError(f"{path} is not stereo - left/right streams need 2 channels")
    if sr != SR:
        x = signal.resample_poly(x, SR, sr, axis=0).astype(np.float32)
    return x[:, 0], x[:, 1]


# ------------------------------------------------------------------ wav2vec 2.0
class W2VExtractor:
    def __init__(self, model_name, layer, device):
        import torch
        from transformers import Wav2Vec2Model
        self.torch = torch
        self.device = device
        self.layer = layer
        m = Wav2Vec2Model.from_pretrained(model_name)
        # hidden_states[layer] == output of the `layer`-th transformer block == input of block layer+1,
        # so blocks after layer+1 are never needed.
        m.encoder.layers = m.encoder.layers[: layer + 1]
        self.model = m.to(device).eval()

    def __call__(self, wav):
        torch = self.torch
        x = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)
        with torch.no_grad():
            out = self.model(torch.from_numpy(x)[None].to(self.device), output_hidden_states=True)
        h = out.hidden_states[self.layer][0].float().cpu().numpy()    # (frames, 1024)
        times = (np.arange(h.shape[0]) * 320 + 200) / SR              # frame centres in seconds
        return h, times


def resample_to_eeg(feats, times, n_samples):
    """feats (frames, dim) at irregular times -> (dim, n_samples) at FS Hz (linear interpolation)."""
    t = np.arange(n_samples) / FS
    out = np.empty((feats.shape[1], n_samples), dtype=np.float32)
    for d in range(feats.shape[1]):
        out[d] = np.interp(t, times, feats[:, d])
    return out


# ------------------------------------------------------------------ Mel
def _mel_filterbank(n_fft, sr, n_mels, fmin, fmax):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(ce - lo, 1e-8)
        down = (hi - freqs) / max(hi - ce, 1e-8)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def mel_features(wav, n_samples, n_fft=512):
    """-> (n_mels, n_samples) log-Mel at exactly FS frames per second (hop = 16000/128 = 125)."""
    hop = SR // FS
    _, _, Z = signal.stft(wav, fs=SR, nperseg=n_fft, noverlap=n_fft - hop,
                          boundary="zeros", padded=True)
    power = np.abs(Z) ** 2                                   # (freq, frames); frame i centred at i/FS s
    mel = _mel_filterbank(n_fft, SR, N_MELS, MEL_FMIN, MEL_FMAX) @ power
    mel = np.log(mel + 1e-8).astype(np.float32)
    out = np.zeros((N_MELS, n_samples), dtype=np.float32)
    k = min(n_samples, mel.shape[1])
    out[:, :k] = mel[:, :k]
    if k < n_samples:
        out[:, k:] = mel[:, k - 1:k]
    return out
