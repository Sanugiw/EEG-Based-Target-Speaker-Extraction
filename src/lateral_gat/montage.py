"""Montage for LateralGAT: mirror pairs, electrode positions and the graph.

The 62 AASD channels are 27 left/right mirror pairs (odd/even 10-05 suffixes,
e.g. P7/P8) plus 8 midline channels. Positions come from REVE's position bank
(CB1/CB2 approximated by I1/I2) and are made exactly mirror-symmetric, so the
graph and its edge features are unchanged when the hemispheres are swapped.
"""

from pathlib import Path

import numpy as np

from Encoder.analyze_reve_embeddings import CHANNELS


POSITIONS_CACHE = Path(__file__).resolve().parents[2] / "cache" / "lateral_gat" / "positions.npy"
EDGE_FEATURES = ("distance", "mirror", "self")


def mirror_partner(channel):
    """``P7 -> P8``, ``P8 -> P7``; midline channels (``...Z``) are their own partner."""
    if not channel[-1].isdigit():
        return channel
    digit = int(channel[-1])
    return channel[:-1] + str(digit + 1 if digit % 2 else digit - 1)


def mirror_permutation():
    """Index of each channel's mirror partner: ``x[:, perm]`` swaps the hemispheres."""
    return np.array([CHANNELS.index(mirror_partner(channel)) for channel in CHANNELS])


def hemisphere_pairs():
    """``(left, right)`` channel indices of the 27 mirror pairs."""
    left = np.array([i for i, c in enumerate(CHANNELS) if c[-1].isdigit() and int(c[-1]) % 2])
    return left, mirror_permutation()[left]


def mirror_pair_ids():
    """One id per channel, shared by mirror partners (27 pairs + 8 midline = 35 ids)."""
    perm = mirror_permutation()
    ids = {}
    return np.array([ids.setdefault(min(i, perm[i]), len(ids)) for i in range(len(CHANNELS))])


def electrode_positions():
    """``(62, 3)`` positions in metres (x from left to right), exactly mirror-symmetric."""
    if POSITIONS_CACHE.exists():
        positions = np.load(POSITIONS_CACHE)
    else:
        from transformers import AutoModel

        from Encoder.analyze_reve_embeddings import resolve_positions

        bank = AutoModel.from_pretrained("brain-bzh/reve-positions", trust_remote_code=True)
        positions = resolve_positions(bank)[0].detach().numpy().astype(np.float32)
        POSITIONS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.save(POSITIONS_CACHE, positions)
    mirrored = positions[mirror_permutation()] * np.array([-1, 1, 1], dtype=np.float32)
    return (positions + mirrored) / 2


def build_graph(k_neighbours):
    """Adjacency ``(62, 62)`` and edge features ``(62, 62, 3)``: distance, mirror pair, self-loop.

    Edges: each channel's ``k_neighbours`` nearest channels (made symmetric
    and mirror-symmetric), every mirror pair, and self-loops. With
    ``k_neighbours=0`` only self-loops remain, i.e. no message passing.
    Distances are in units of the mean nearest-neighbour distance.
    """
    positions = electrode_positions()
    n = len(positions)
    distance = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    eye = np.eye(n, dtype=bool)
    left, right = hemisphere_pairs()
    mirror = np.zeros((n, n), dtype=bool)
    mirror[left, right] = mirror[right, left] = True

    adjacency = eye.copy()
    if k_neighbours > 0:
        neighbours = np.argsort(distance, axis=1)[:, 1:k_neighbours + 1]
        adjacency[np.repeat(np.arange(n), k_neighbours), neighbours.ravel()] = True
        adjacency |= adjacency.T
        perm = mirror_permutation()
        adjacency |= adjacency[np.ix_(perm, perm)]
        adjacency |= mirror

    scale = np.sort(distance, axis=1)[:, 1].mean()
    features = np.stack([distance / scale, mirror, eye], axis=-1).astype(np.float32)
    return adjacency, features
