"""Sanity check of pretrained CBraMod on AASD windows, before fine-tuning.

Loads the published weights (strict), then for each scaling mode reports the
input range and how well the frozen model reconstructs randomly masked
patches (50% Bernoulli mask, as in CBraMod pretraining). The normalized MSE
is the masked-patch MSE divided by the mean power of those patches: 1.0 is no
better than predicting zeros, so values well below 1 mean the windows look
like the pretraining data to the model.

Example:
    PYTHONPATH=src python src/cbramod/check_cbramod.py --subject S1
"""

import argparse
import json

import numpy as np
import torch

from cbramod.cbramod_data import SCALING_MODES, load_dataset, log
from cbramod.cbramod_model import load_cbramod


@torch.no_grad()
def masked_reconstruction(model, eeg, batch_size, seed):
    """Normalized MSE on masked and on visible patches, over all windows."""
    generator = torch.Generator(device=eeg.device).manual_seed(seed)
    totals = {"masked_error": 0.0, "masked_power": 0.0, "visible_error": 0.0, "visible_power": 0.0}
    for start in range(0, len(eeg), batch_size):
        x = eeg[start:start + batch_size].float()
        mask = torch.bernoulli(torch.full(x.shape[:3], 0.5, device=x.device), generator=generator).long()
        error = (model(x, mask=mask) - x) ** 2
        for name, selected in [("masked", mask == 1), ("visible", mask == 0)]:
            totals[f"{name}_error"] += error[selected].sum().item()
            totals[f"{name}_power"] += (x[selected] ** 2).sum().item()
    return {
        "masked_nmse": totals["masked_error"] / totals["masked_power"],
        "visible_nmse": totals["visible_error"] / totals["visible_power"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--subject", default="S1")
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--max-windows", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_cbramod(device, keep_reconstruction_head=True).eval()
    backbone = load_cbramod(device).eval()
    log(f"CBraMod loaded: {sum(p.numel() for p in backbone.parameters()) / 1e6:.2f}M parameters")

    report = {}
    for scaling in SCALING_MODES:
        log(f"scaling {scaling}")
        eeg, _, _, _ = load_dataset(args.data_root, [args.subject], args.window_seconds, scaling, device)
        rng = np.random.default_rng(args.seed)
        chosen = np.sort(rng.choice(len(eeg), size=min(args.max_windows, len(eeg)), replace=False))
        eeg = eeg[torch.from_numpy(chosen).to(device)]
        values = eeg.float()
        with torch.no_grad():
            features_shape = list(backbone(values[:2]).shape)
        report[scaling] = {
            "input_shape": list(eeg.shape),
            "feature_shape": features_shape,
            "input_std": values.std().item(),
            "fraction_abs_above_1": (values.abs() > 1).float().mean().item(),
            **masked_reconstruction(model, eeg, args.batch_size, args.seed),
        }
        log("  " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in report[scaling].items()}))
    log("done")


if __name__ == "__main__":
    main()
