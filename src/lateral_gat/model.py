"""LateralGAT: a lateralization-aware graph attention network for Left/Right AASD.

    aligned EEG window (62 channels, 128 Hz)
      -> NodeEncoder, the same weights for every channel: log band power
         (delta..gamma) over 0.5 s sub-windows + learned temporal filters
         followed by log power
      -> + embedding of the channel's mirror pair (P7 and P8 share one)
      -> GraphBlocks: GATv2 attention over the montage graph (edge features:
         distance, mirror pair, self-loop) + feed-forward, pre-norm residual
      -> antisymmetric readout: z = sum over pairs of w_p . (h_left - h_right)

Logits are ``[-z/2, z/2]`` (Left, Right). Every stage before the readout
treats mirror partners identically, so the hidden states of a mirrored input
are the mirrored hidden states, and the antisymmetric readout then gives
z(mirror(x)) = -z(x) exactly: swapping the hemispheres flips the prediction.

Ablations: ``readout="flatten"`` (one linear layer on all node states, with a
bias) drops the antisymmetry; ``k_neighbours=0`` keeps only self-loops, i.e.
the same network without message passing between channels.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lateral_gat.montage import EDGE_FEATURES, build_graph, hemisphere_pairs, mirror_pair_ids


BANDS_HZ = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
READOUTS = ("antisymmetric", "flatten")


class NodeEncoder(nn.Module):
    """Per-channel features of the raw window, computed with the same weights for every channel."""

    def __init__(self, n_samples, dim, sampling_hz=128, segment=64, hop=32, n_filters=16,
                 filter_length=33, time_bins=4, dropout=0.0):
        super().__init__()
        if n_samples < segment:
            raise ValueError(f"windows need at least {segment} samples")
        self.segment, self.hop, self.time_bins = segment, hop, time_bins
        n_steps = (n_samples - segment) // hop + 1
        freqs = np.fft.rfftfreq(segment, 1 / sampling_hz)
        bands = np.zeros((len(freqs), len(BANDS_HZ)), dtype=np.float32)
        for band, (low, high) in enumerate(BANDS_HZ):
            selected = (freqs >= low) & (freqs < high)
            bands[selected, band] = 1 / selected.sum()
        self.register_buffer("bands", torch.from_numpy(bands))
        self.register_buffer("taper", torch.hann_window(segment))
        self.filters = nn.Conv1d(1, n_filters, filter_length, padding=filter_length // 2, bias=False)
        n_features = n_steps * len(BANDS_HZ) + n_filters * time_bins
        # BatchNorm (not LayerNorm) so the absolute power of a channel, and
        # hence left/right power differences, are kept.
        self.norm = nn.BatchNorm1d(n_features)
        self.project = nn.Sequential(
            nn.Linear(n_features, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )

    def forward(self, eeg):
        batch, channels, samples = eeg.shape
        flat = eeg.reshape(batch * channels, samples)
        segments = flat.unfold(1, self.segment, self.hop) * self.taper
        power = torch.fft.rfft(segments, dim=-1).abs().square() @ self.bands
        spectral = torch.log(power + 1e-6).flatten(1)
        filtered = self.filters(flat[:, None]).square()
        learned = torch.log(F.adaptive_avg_pool1d(filtered, self.time_bins) + 1e-6).flatten(1)
        features = self.norm(torch.cat([spectral, learned], dim=1))
        return self.project(features).view(batch, channels, -1)


class GATv2Layer(nn.Module):
    """Dense multi-head GATv2 (Brody et al., 2022) with edge features in the attention scores."""

    def __init__(self, dim, heads, edge_dim, dropout):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.receiver = nn.Linear(dim, dim)
        self.sender = nn.Linear(dim, dim)
        self.edge = nn.Linear(edge_dim, dim, bias=False)
        self.score = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.score)
        self.out = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, h, adjacency, edge_features):
        # h: (batch, nodes, dim); adjacency: (batch or 1, nodes, nodes); edge_features: (nodes, nodes, edge_dim)
        batch, nodes, dim = h.shape
        receiver = self.receiver(h).view(batch, nodes, 1, self.heads, self.head_dim)
        sender = self.sender(h).view(batch, 1, nodes, self.heads, self.head_dim)
        edge = self.edge(edge_features).view(1, nodes, nodes, self.heads, self.head_dim)
        scores = (F.leaky_relu(receiver + sender + edge, 0.2) * self.score).sum(-1)  # (b, i, j, heads)
        scores = scores.masked_fill(~adjacency[..., None], float("-inf"))
        attention = self.attention_dropout(torch.softmax(scores, dim=2))
        messages = torch.einsum("bijh,bjhd->bihd", attention, sender.squeeze(1))
        return self.out(messages.reshape(batch, nodes, dim))


class GraphBlock(nn.Module):
    def __init__(self, dim, heads, edge_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = GATv2Layer(dim, heads, edge_dim, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, adjacency, edge_features):
        h = h + self.dropout(self.attention(self.norm1(h), adjacency, edge_features))
        return h + self.dropout(self.ffn(self.norm2(h)))


class LateralGAT(nn.Module):
    def __init__(self, n_samples, dim=64, heads=4, layers=3, k_neighbours=6, readout="antisymmetric",
                 dropout=0.25, drop_edge=0.1):
        super().__init__()
        adjacency, edge_features = build_graph(k_neighbours)
        left, right = hemisphere_pairs()
        self.register_buffer("adjacency", torch.from_numpy(adjacency))
        self.register_buffer("edge_features", torch.from_numpy(edge_features))
        self.register_buffer("pair_ids", torch.from_numpy(mirror_pair_ids()))
        self.register_buffer("left", torch.from_numpy(left))
        self.register_buffer("right", torch.from_numpy(right))
        self.drop_edge = drop_edge
        self.readout = readout

        self.nodes = NodeEncoder(n_samples, dim, dropout=dropout)
        self.pair_embedding = nn.Embedding(int(self.pair_ids.max()) + 1, dim)
        self.blocks = nn.ModuleList(GraphBlock(dim, heads, len(EDGE_FEATURES), dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        if readout == "antisymmetric":
            self.pair_weights = nn.Parameter(torch.randn(len(left), dim) * 0.02)
        elif readout == "flatten":
            self.head = nn.Linear(len(self.pair_ids) * dim, 1)
        else:
            raise ValueError(f"unknown readout: {readout}")

    def forward(self, eeg):
        """Logits ``(batch, 2)`` for (Left, Right); their difference is the Right-minus-Left score z."""
        h = self.nodes(eeg) + self.pair_embedding(self.pair_ids)
        adjacency = self.adjacency[None]
        if self.training and self.drop_edge > 0:
            keep = torch.rand((h.size(0), *self.adjacency.shape), device=h.device) >= self.drop_edge
            self_loops = torch.eye(len(self.adjacency), dtype=torch.bool, device=h.device)
            adjacency = adjacency & (keep | self_loops)
        for block in self.blocks:
            h = block(h, adjacency, self.edge_features)
        h = self.dropout(self.norm(h))
        if self.readout == "antisymmetric":
            z = ((h[:, self.left] - h[:, self.right]) * self.pair_weights).sum(dim=(1, 2))
        else:
            z = self.head(h.flatten(1)).squeeze(1)
        return torch.stack([-z, z], dim=1) / 2
