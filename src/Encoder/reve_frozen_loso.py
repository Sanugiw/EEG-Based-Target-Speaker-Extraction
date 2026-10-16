"""Leave-one-subject-out probes on frozen REVE features (no fine-tuning).

For each setup (the best 4 s and 1 s frozen-probe configurations from the
within-subject sweeps) all 18 subjects are encoded once with a frozen REVE,
then for every test subject a standardized logistic-regression probe is fit on
all windows of the other 17 subjects and evaluated on the held-out subject.
A log band-power probe is evaluated on the same folds.

Features are kept on the GPU in float16 and the probe is fit with chunked,
full-batch L-BFGS (the same objective as scikit-learn's LogisticRegression
after StandardScaler), so even the ~59k-window 1 s setup fits in memory.

Example:
    PYTHONPATH=src python src/Encoder/reve_frozen_loso.py --test-subjects S2 S8 S11 S12 S18
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoModel

from Encoder.analyze_reve_embeddings import encode, resolve_positions
from Encoder.band_power import log_band_power
from Encoder.reve_cross_subject import bootstrap_ci
from Encoder.reve_finetune_loso import ALL_SUBJECTS, load_dataset


SETUPS = {
    "4s": {"window_seconds": 4, "normalization": "trial", "layer": 22},
    "1s": {"window_seconds": 1, "normalization": "subject", "layer": 16},
}


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


@torch.no_grad()
def channel_features(model, eeg, positions, layer, batch_size):
    """Layer ``layer`` channel tokens averaged over time and flattened, as float16."""
    model.eval()
    features = []
    for start in range(0, len(eeg), batch_size):
        batch = eeg[start:start + batch_size].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            latent = encode(model, batch, positions.expand(batch.size(0), -1, -1), layer)
        features.append(latent.float().mean(dim=2).flatten(1).half())
    return torch.cat(features)


def chunked_logistic_regression(features, labels, train_idx, test_idx, C=1.0, chunk=8192, max_iter=500):
    """Standardize + L2 logistic regression without materializing the training matrix.

    ``features`` may be float16; each chunk is cast to float32 on the fly.
    Minimizes mean log-loss + ||w||^2 / (2 C n), i.e. scikit-learn's objective
    divided by n.
    """
    device = features.device
    train = torch.from_numpy(train_idx).to(device)
    y = torch.from_numpy(labels[train_idx]).to(device).float() * 2 - 1
    n, dim = len(train), features.shape[1]

    total = torch.zeros(dim, device=device, dtype=torch.float64)
    total_sq = torch.zeros_like(total)
    for start in range(0, n, chunk):
        block = features[train[start:start + chunk]].double()
        total += block.sum(0)
        total_sq += (block ** 2).sum(0)
    mean = (total / n).float()
    std = torch.sqrt(torch.clamp(total_sq / n - (total / n) ** 2, min=0)).float()
    std = torch.where(std > 0, std, torch.ones_like(std))

    weights = torch.zeros(dim, device=device, requires_grad=True)
    bias = torch.zeros(1, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights, bias], max_iter=max_iter, tolerance_grad=1e-6, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss_value = 0.0
        for start in range(0, n, chunk):
            rows = train[start:start + chunk]
            x = (features[rows].float() - mean) / std
            loss = F.softplus(-y[start:start + chunk] * (x @ weights + bias)).sum() / n
            loss.backward()
            loss_value += loss.item()
        penalty = (weights @ weights) / (2 * C * n)
        penalty.backward()
        return torch.tensor(loss_value + penalty.item())

    optimizer.step(closure)
    with torch.no_grad():
        test = torch.from_numpy(test_idx).to(device)
        scores = torch.cat([
            ((features[test[s:s + chunk]].float() - mean) / std) @ weights + bias
            for s in range(0, len(test), chunk)
        ])
    return (scores > 0).long().cpu().numpy()


def evaluate(features, labels, trials, train_idx, test_idx, n_boot, seed):
    predictions = chunked_logistic_regression(features, labels, train_idx, test_idx)
    low, high = bootstrap_ci(labels[test_idx], predictions, trials[test_idx], n_boot, seed)
    return {
        "test_bal_acc": float(balanced_accuracy_score(labels[test_idx], predictions)),
        "test_bal_acc_ci95": [low, high],
        "predicted_right_fraction": float(predictions.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="dataset/eeg")
    parser.add_argument("--output-dir", default="results/Encoder/reve_frozen_loso")
    parser.add_argument("--test-subjects", nargs="+", default=["S2", "S8", "S11", "S12", "S18"])
    parser.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = AutoModel.from_pretrained("brain-bzh/reve-base", trust_remote_code=True).to(device)
    positions, _ = resolve_positions(
        AutoModel.from_pretrained("brain-bzh/reve-positions", trust_remote_code=True)
    )
    positions = positions.unsqueeze(0).to(device)

    results_path = output_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for setup_name in args.setups:
        setup = SETUPS[setup_name]
        if setup_name in results and all(s in results[setup_name]["folds"] for s in args.test_subjects):
            log(f"skip {setup_name} (already done)")
            continue
        log(f"{setup_name}: {setup} - loading all subjects")
        eeg, labels, subject_ids, trials = load_dataset(
            args.data_root, ALL_SUBJECTS, setup["window_seconds"], setup["normalization"],
            args.seed, device,
        )
        log(f"  encoding {tuple(eeg.shape)} at layer {setup['layer']}")
        spaces = {"frozen_reve": channel_features(model, eeg, positions, setup["layer"], args.batch_size)}
        spaces["bandpower"] = torch.from_numpy(np.concatenate([
            log_band_power(eeg[i:i + 1024].float().cpu().numpy()).reshape(min(1024, len(eeg) - i), -1)
            for i in range(0, len(eeg), 1024)
        ])).to(device)
        del eeg
        torch.cuda.empty_cache()

        setup_result = results.get(setup_name, {"setup": setup, "folds": {}})
        for fold_number, test_subject in enumerate(args.test_subjects):
            test_mask = subject_ids == test_subject
            train_idx, test_idx = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
            fold = {"train_windows": int(len(train_idx)), "test_windows": int(len(test_idx))}
            for name, features in spaces.items():
                fold[name] = evaluate(
                    features, labels, trials, train_idx, test_idx, args.bootstrap, args.seed + fold_number
                )
            setup_result["folds"][test_subject] = fold
            log(
                f"  {test_subject}: frozen REVE {fold['frozen_reve']['test_bal_acc']:.3f} "
                f"{[round(v, 3) for v in fold['frozen_reve']['test_bal_acc_ci95']]} | "
                f"band power {fold['bandpower']['test_bal_acc']:.3f}"
            )
            results[setup_name] = setup_result
            results_path.write_text(json.dumps(results, indent=1))
        for name in spaces:
            values = [setup_result["folds"][s][name]["test_bal_acc"] for s in args.test_subjects]
            setup_result[f"{name}_mean"] = float(np.mean(values))
        log(f"  {setup_name} mean: frozen REVE {setup_result['frozen_reve_mean']:.3f} | "
            f"band power {setup_result['bandpower_mean']:.3f}")
        results_path.write_text(json.dumps(results, indent=1))
        del spaces
        torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
