"""Condition tokens for the uDiT cross-attention, on the 50 Hz DAC grid.

  none       learned null tokens (no-EEG baseline)
  e          NODE_V2 e(t) -> learned causal resampler 64 -> 50 Hz, 64 -> 256 dims
  e_ear      + P(attend right) from the ear head
  e_ear_haz  + P(switch) from the hazard head               (proposed)
  oracle     ECAPA embedding of the truly attended talker per frame (diagnostic, uses ground-truth labels)
The probabilities are moved to 50 Hz causally: DAC frame m takes NODE_V2 frame floor((m + 1) * 64 / 50) - 1, the
last EEG frame complete by the end of audio frame m. All inputs include eeg_ctx_s of history, cropped afterwards.
"""
import torch
import torch.nn as nn

from ..resample import EEGResampler

MODES = ("none", "e", "e_ear", "e_ear_haz", "oracle")


class Conditioner(nn.Module):
    def __init__(self, mode, hidden_dim=256, eeg_dim=256, node_fs=64, latent_fs=50):
        super().__init__()
        assert mode in MODES, mode
        self.mode, self.node_fs, self.latent_fs = mode, node_fs, latent_fs
        if mode == "none":
            self.null = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            return
        if mode == "oracle":
            n_in = 192
        else:
            self.resampler = EEGResampler(d_in=64, d_out=eeg_dim, fs_in=node_fs, fs_out=latent_fs)
            n_in = eeg_dim + ("ear" in mode) + ("haz" in mode)
        self.proj = nn.Sequential(nn.Linear(n_in, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.pos = nn.Parameter(torch.zeros(1, 1, hidden_dim))

    def causal_index(self, n_in, device):
        m = torch.arange(n_in * self.latent_fs // self.node_fs, device=device)
        return (m + 1) * self.node_fs // self.latent_fs - 1

    def forward(self, feats, T, cue=None):
        """feats (B, ctx + n, 66) at 64 Hz; cue (B, T, 192) for oracle -> (B, T, hidden)."""
        B = feats.shape[0]
        if self.mode == "none":
            return self.null.expand(B, T, -1)
        if self.mode == "oracle":
            return self.proj(cue) + self.pos
        e = self.resampler(feats[..., :64].transpose(1, 2)).transpose(1, 2)[:, -T:]
        parts = [e]
        idx = self.causal_index(feats.shape[1], feats.device)[-T:]
        if "ear" in self.mode:
            parts.append(torch.sigmoid(feats[:, idx, 64:65]))
        if "haz" in self.mode:
            parts.append(torch.sigmoid(feats[:, idx, 65:66]))
        return self.proj(torch.cat(parts, -1)) + self.pos
