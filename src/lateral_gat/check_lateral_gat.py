"""Sanity checks for LateralGAT before training (~30 s).

1. Montage and graph: mirror pairs, node degrees, and that the graph is
   unchanged when the hemispheres are swapped.
2. Mirror antisymmetry: with random weights, z(mirror(x)) = -z(x) must hold
   for the antisymmetric readout (and generally fails for ``flatten``).
3. Data: one subject's aligned windows (after Euclidean alignment the mean
   window covariance should be close to the identity), and a forward pass.

Example:
    PYTHONPATH=src python src/lateral_gat/check_lateral_gat.py --subject S1
"""

import argparse

import numpy as np
import torch

from Encoder.analyze_reve_embeddings import CHANNELS
from lateral_gat.data import ALIGNMENTS, SOURCE_HZ, load_dataset, log
from lateral_gat.model import READOUTS, LateralGAT
from lateral_gat.montage import build_graph, hemisphere_pairs, mirror_permutation


def right_minus_left(model, eeg):
    logits = model(eeg)
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--subject", default="S1")
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--knn", type=int, default=6)
    parser.add_argument("--ea-shrinkage", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    n_samples = round(args.window_seconds * SOURCE_HZ)

    perm = mirror_permutation()
    left, right = hemisphere_pairs()
    adjacency, features = build_graph(args.knn)
    degree = adjacency.sum(1) - 1
    log(f"{len(left)} mirror pairs, e.g. {[f'{CHANNELS[a]}/{CHANNELS[b]}' for a, b in zip(left[:4], right[:4])]}")
    log(f"graph (k={args.knn}): {int((adjacency.sum() - len(adjacency)) / 2)} edges, "
        f"degree {degree.min()}-{degree.max()} (mean {degree.mean():.1f})")
    assert np.array_equal(adjacency, adjacency.T), "graph is not symmetric"
    assert np.array_equal(adjacency, adjacency[np.ix_(perm, perm)]), "graph changes under mirroring"
    assert np.allclose(features, features[np.ix_(perm, perm)]), "edge features change under mirroring"

    torch.manual_seed(0)
    x = torch.randn(8, 62, n_samples, device=device)
    for readout in READOUTS:
        model = LateralGAT(n_samples, k_neighbours=args.knn, readout=readout).to(device).eval()
        z, z_mirrored = right_minus_left(model, x), right_minus_left(model, x[:, perm])
        error = (z + z_mirrored).abs().max().item() / z.abs().max().item()
        log(f"readout {readout}: {sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters | "
            f"max |z(x) + z(mirror x)| / max |z| = {error:.1e}")
        if readout == "antisymmetric":
            assert error < 1e-3, "antisymmetric readout is not antisymmetric"

    model = LateralGAT(n_samples, k_neighbours=args.knn).to(device).eval()
    for alignment in ALIGNMENTS:
        eeg, labels, _, _ = load_dataset(
            args.data_root, [args.subject], args.window_seconds, alignment, args.ea_shrinkage, device
        )
        values = eeg.float()
        covariance = torch.einsum("nct,ndt->cd", values, values) / (values.shape[0] * values.shape[2])
        diagonal = covariance.diagonal()
        off_diagonal = covariance - torch.diag(diagonal)
        z = right_minus_left(model, values[:256])
        log(f"{alignment}: {tuple(eeg.shape)} | mean window covariance: diagonal {diagonal.mean():.2f} "
            f"({diagonal.min():.2f}-{diagonal.max():.2f}), mean |off-diagonal| {off_diagonal.abs().mean():.3f} | "
            f"max |x| {values.abs().max():.1f} | forward ok: z {tuple(z.shape)}, finite {bool(z.isfinite().all())}")
    log("all checks passed")


if __name__ == "__main__":
    main()
