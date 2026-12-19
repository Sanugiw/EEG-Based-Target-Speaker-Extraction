"""Compare two-second decoders on five held-out AASD stimulus folds."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from transfomer_model import config as transformer_config
from transfomer_model.transformer_model import EEGTransformer

from src.Encoder_NODE.config import CACHE_DIR, CHANNELS, EEG_FS
from src.direction_aad import covariance, train
from src.direction_aad.data import WINDOW, Windows, load_raw_windows, scale_windows


MODELS = ("pool", "two_scale", "covariance", "transformer")
N_FOLDS = 5
VAL_MIXTURES_PER_CONDITION = 4


def make_folds(listens, seed):
    condition_by_mixture = {}
    for listen in listens:
        mix, condition = listen["mix_file"], listen["left_gender"]
        if condition_by_mixture.setdefault(mix, condition) != condition:
            raise ValueError(f"Inconsistent left-ear talker metadata for {mix}")
    by_condition = defaultdict(list)
    for mix, condition in sorted(condition_by_mixture.items()):
        by_condition[condition].append(mix)

    rng = np.random.default_rng(seed)
    partitions = [np.array_split(rng.permutation(groups), N_FOLDS) for groups in by_condition.values()]
    folds = []
    for outer in range(N_FOLDS):
        test = np.concatenate([parts[outer] for parts in partitions])
        candidates = [np.concatenate([part for i, part in enumerate(parts) if i != outer])
                      for parts in partitions]
        val = np.concatenate([rng.choice(group, VAL_MIXTURES_PER_CONDITION, replace=False) for group in candidates])
        train_mixes = set(condition_by_mixture) - set(test) - set(val)
        folds.append(dict(train=sorted(train_mixes), val=sorted(val.tolist()), test=sorted(test.tolist())))
    return folds


def take(windows, rows):
    return Windows(windows.eeg[rows], windows.labels[rows], windows.subjects[rows],
                   windows.mixtures[rows], windows.far_from_press[rows])


def concatenate_windows(splits):
    return Windows(*(np.concatenate([getattr(split, field) for split in splits])
                     for field in Windows.__dataclass_fields__))


def write_json(file, data):
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(file)


@torch.inference_mode()
def transformer_predict(model, eeg, batch_size, amp):
    model.eval()
    with torch.autocast(eeg.device.type, torch.bfloat16, enabled=amp):
        return torch.cat([model(batch.float()).argmax(-1) for batch in eeg.split(batch_size)]).cpu().numpy()


def fit_transformer(tensors, windows, args, path, device):
    torch.manual_seed(args.seed)
    model = EEGTransformer(len(CHANNELS)).to(device)
    use_cuda = device.type == "cuda"
    amp = use_cuda and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.Adam(model.parameters(), lr=transformer_config.LR,
                                 weight_decay=transformer_config.WEIGHT_DECAY, fused=use_cuda)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    eeg = tensors["train"]
    target = torch.from_numpy(windows["train"].labels).to(device)
    history, best, best_epoch = [], -1, 0
    for epoch in range(1, args.transformer_epochs + 1):
        start = time.monotonic()
        model.train()
        losses = []
        batches = torch.randperm(len(eeg), generator=rng, device=device).split(args.transformer_batch)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(eeg[batch].float()), target[batch])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(batch))
        val = train.metrics(transformer_predict(model, tensors["val"], args.transformer_batch, amp),
                            windows["val"].labels)
        val_score = val["balanced_accuracy"]
        loss = (torch.stack(losses).sum() / len(eeg)).item()
        seconds = time.monotonic() - start
        history.append(dict(epoch=epoch, train_loss=loss, val=val, seconds=seconds))
        improved = val_score > best
        if improved:
            best, best_epoch = val_score, epoch
            temporary = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), epoch=epoch, seed=args.seed), temporary)
            temporary.replace(path)
        print(f"transformer epoch {epoch:02d} | loss {loss:.4f} | val bal. {val_score:.2%} | {seconds:.1f}s"
              + (" | best" if improved else ""), flush=True)
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    pred = transformer_predict(model, tensors["test"], args.transformer_batch, amp)
    return pred, dict(best_epoch=best_epoch, history=history, bfloat16=amp,
                      parameters=sum(p.numel() for p in model.parameters()))


def run_fold(all_windows, fold, folder, args, device):
    rows = {split: np.flatnonzero(np.isin(all_windows.mixtures, groups)) for split, groups in fold.items()}
    if args.max_windows:
        rng = np.random.default_rng(args.seed)
        rows = {split: np.sort(rng.choice(indices, min(len(indices), args.max_windows), replace=False))
                for split, indices in rows.items()}
    print(f"{folder.name} | " + " | ".join(f"{split} {len(ids)} windows" for split, ids in rows.items()), flush=True)
    windows = {split: take(all_windows, ids) for split, ids in rows.items()}
    scaled, global_scale, _ = scale_windows(windows)
    np.save(folder / "channel_scales.npy", global_scale)
    results = {}
    if any(name != "covariance" for name in args.models):
        tensors = {split: torch.from_numpy(data).to(device) for split, data in scaled.items()}
    for name in args.models:
        record = folder / f"{name}.json"
        if record.exists():
            results[name] = json.loads(record.read_text())
            continue
        start = time.monotonic()
        if name == "covariance":
            model, history = covariance.fit(scaled, windows)
            pred = covariance.predict(model, scaled["test"])
            joblib.dump(model, folder / "covariance.joblib")
            fit = dict(history=history, selected_C=model[-1][-1].C)
        elif name == "transformer":
            pred, fit = fit_transformer(tensors, windows, args, folder / "transformer.pt", device)
        else:
            pool_args = SimpleNamespace(seed=args.seed, out=folder, epochs=args.pool_epochs,
                                        patience=args.patience, batch_size=128)
            model, fit = train.train_model(name, "pool", "global", name == "two_scale",
                                           tensors, windows, pool_args, device)
            pred = train.predict(model, tensors["test"], pool_args.batch_size)
        result = dict(fit=fit, test=train.summarize_predictions(pred, windows["test"]),
                      test_rows=rows["test"].tolist(), predictions=pred.astype(int).tolist(),
                      seconds=time.monotonic() - start)
        write_json(record, result)
        results[name] = result
        print(f"{folder.name} {name} TEST | mean participant {result['test']['mean_subject_accuracy']:.2%} | "
              f"balanced {result['test']['overall']['balanced_accuracy']:.2%}", flush=True)
    return results


def collect_out_of_fold(windows, folds, models, paired_baseline="transformer"):
    summary, predictions = {}, {}
    common_rows = None
    for name in models:
        rows = np.concatenate([fold[name]["test_rows"] for fold in folds])
        order = rows.argsort()
        rows = rows[order]
        if len(np.unique(rows)) != len(rows) or (common_rows is not None and not np.array_equal(rows, common_rows)):
            raise ValueError("Expected exactly one prediction per tested window and model")
        common_rows = rows
        pred = np.concatenate([fold[name]["predictions"] for fold in folds])[order]
        predictions[name] = pred
        summary[name] = train.summarize_predictions(pred, take(windows, rows))

    # Resample both participants and stimuli because their recordings cross one another.
    subject_names, subject = np.unique(windows.subjects[common_rows], return_inverse=True)
    mixture_names, mixture = np.unique(windows.mixtures[common_rows], return_inverse=True)
    labels = windows.labels[common_rows]
    shape = (len(subject_names), len(mixture_names))
    counts = np.zeros(shape)
    np.add.at(counts, (subject, mixture), 1)
    rng = np.random.default_rng(639)
    subject_weights = rng.multinomial(shape[0], np.full(shape[0], 1 / shape[0]), size=2000)
    mix_weights = rng.multinomial(shape[1], np.full(shape[1], 1 / shape[1]), size=2000)
    denominators = mix_weights @ counts.T
    weights = subject_weights * (denominators > 0)
    samples = {}
    for name, pred in predictions.items():
        correct = np.zeros(shape)
        np.add.at(correct, (subject, mixture), pred == labels)
        accuracy = (mix_weights @ correct.T) / denominators.clip(min=1)
        samples[name] = (accuracy * weights).sum(axis=1) / weights.sum(axis=1)
        summary[name]["mean_subject_accuracy_ci"] = np.quantile(samples[name], [0.025, 0.975]).tolist()
    if paired_baseline in samples:
        for name in samples:
            if name != paired_baseline:
                difference = samples[name] - samples[paired_baseline]
                summary[name][f"paired_vs_{paired_baseline}_ci"] = np.quantile(difference, [0.025, 0.975]).tolist()
    return summary, len(common_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=1729)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--pool-epochs", type=int, default=35)
    parser.add_argument("--transformer-epochs", type=int, default=transformer_config.EPOCHS)
    parser.add_argument("--transformer-batch", type=int, default=64)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--fold-limit", type=int, default=N_FOLDS, choices=range(1, N_FOLDS + 1))
    parser.add_argument("--max-windows", type=int, help="Smoke test only: cap windows per split per fold")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    start = time.monotonic()
    listens = json.loads((CACHE_DIR / "listens.json").read_text())
    folds = make_folds(listens, args.split_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    config = {key: value for key, value in vars(args).items() if key != "out"}
    manifest = dict(folds=folds, settings=config, window_seconds=WINDOW / EEG_FS)
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error("Output directory already contains a benchmark with different settings")
    write_json(manifest_path, manifest)

    print(f"Loading fixed-grid EEG windows on {device}", flush=True)
    raw, _ = load_raw_windows()
    windows = concatenate_windows(raw.values())
    del raw
    results = []
    with threadpool_limits(limits=4):
        for i, fold in enumerate(folds[:args.fold_limit], start=1):
            folder = args.out / f"fold_{i:02d}"
            folder.mkdir(exist_ok=True)
            results.append(run_fold(windows, fold, folder, args, device))
            summary, n_test = collect_out_of_fold(windows, results, args.models)
            write_json(args.out / "summary.json", dict(completed_folds=i, expected_folds=N_FOLDS, n_test=n_test,
                                                       models=summary, elapsed_seconds=time.monotonic() - start))
    print(f"Finished {len(results)} folds | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
