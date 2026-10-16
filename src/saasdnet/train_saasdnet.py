"""
Train + evaluate SAASDNet (single end-to-end streaming run) on the AASD left/right switch data.

    python prepare_data.py ...            # once
    python train_saasdnet.py
    python train_saasdnet.py --epochs 80 --lr 5e-4 --window_sec 1.0
    python train_saasdnet.py --subjects S1 S2 S3        # quick test on a few subjects
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

import saasd_config as cfg
from saasd_dataset import build_datasets, collate
from saasdnet_model import SAASDNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_loss(out, labels, scale, lam):
    y = labels.reshape(-1)
    l_pair = F.cross_entropy(out["corr"].reshape(-1, 2) * scale, y, ignore_index=-100)
    l_spk = F.cross_entropy(out["spk"].reshape(-1, 2), y, ignore_index=-100)
    return l_pair + lam * l_spk, l_pair, l_spk


def run_epoch(model, loader, device, args, optimizer=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, n_tot = 0.0, 0
    y_true, y_pair, y_spk, subj_all = [], [], [], []

    with torch.set_grad_enabled(train):
        for eeg, speech, labels, subj in loader:
            eeg, speech, labels = eeg.to(device), speech.to(device), labels.to(device)
            out = model(eeg, speech)
            valid = labels != -100
            n = int(valid.sum())
            if n == 0:
                continue
            loss, _, _ = compute_loss(out, labels, args.pair_scale, args.lambda_spk)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            tot_loss += loss.item() * n
            n_tot += n
            y_true.append(labels[valid].cpu())
            y_pair.append(out["corr"].argmax(-1)[valid].cpu())
            y_spk.append(out["spk"].argmax(-1)[valid].cpu())
            subj_all.append(subj[:, None].expand_as(labels)[valid.cpu()].cpu())

    y_true, y_pair = torch.cat(y_true).numpy(), torch.cat(y_pair).numpy()
    y_spk, subj_all = torch.cat(y_spk).numpy(), torch.cat(subj_all).numpy()
    return {"loss": tot_loss / n_tot, "acc": float((y_true == y_pair).mean()),
            "spk_acc": float((y_true == y_spk).mean()),
            "y_true": y_true, "y_pred": y_pair, "subj": subj_all}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default=cfg.CACHE_DIR)
    ap.add_argument("--subjects", nargs="+", default=cfg.SUBJECTS)
    ap.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    ap.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    ap.add_argument("--eval_batch_size", type=int, default=cfg.EVAL_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=cfg.LR)
    ap.add_argument("--weight_decay", type=float, default=cfg.WEIGHT_DECAY)
    ap.add_argument("--window_sec", type=float, default=cfg.WINDOW_SEC)
    ap.add_argument("--overlap", type=float, default=cfg.OVERLAP)
    ap.add_argument("--chunk_len", type=int, default=cfg.CHUNK_LEN)
    ap.add_argument("--warmup", type=int, default=cfg.WARMUP)
    ap.add_argument("--lambda_spk", type=float, default=cfg.LAMBDA_SPK)
    ap.add_argument("--pair_scale", type=float, default=cfg.PAIR_SCALE)
    ap.add_argument("--grad_clip", type=float, default=cfg.GRAD_CLIP)
    ap.add_argument("--patience", type=int, default=cfg.ES_PATIENCE)
    ap.add_argument("--workers", type=int, default=cfg.NUM_WORKERS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=os.path.join(cfg.RESULTS_DIR, "single_stage"))
    ap.add_argument("--ckpt_dir", default=cfg.CHECKPOINT_DIR)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    win = int(round(args.window_sec * cfg.FS))
    stride = max(1, int(round(win * (1 - args.overlap))))
    ds, info = build_datasets(args.cache_dir, args.subjects, win, stride, args.chunk_len, args.warmup,
                              cfg.SPLIT_SEED, cfg.TRAIN_FRAC, cfg.VAL_FRAC, split=cfg.SPLIT)
    print(f"Window {win} samples, stride {stride} | trials {info['n_streams']} | windows {info['n_windows']}")
    for k in ("train", "val", "test"):
        print(f"{k} stimuli ({len(info['split_codes'][k])}): {' '.join(info['split_codes'][k])}")

    kw = dict(num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0)
    train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, drop_last=False, **kw)
    val_loader = DataLoader(ds["val"], batch_size=args.eval_batch_size, shuffle=False, **kw)
    test_loader = DataLoader(ds["test"], batch_size=args.eval_batch_size, shuffle=False, **kw)

    model = SAASDNet(info["n_bands"], info["n_channels"], info["speech_dim"], cfg.D_MODEL, cfg.N_HEADS,
                     cfg.TEMP_LAYERS, cfg.DROPOUT, cfg.SAG_HIDDEN, cfg.GATE_INIT).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2, min_lr=1e-5)

    best_acc, bad, history = 0.0, 0, []
    ckpt = os.path.join(args.ckpt_dir, "best_saasdnet.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, device, args, opt)
        va = run_epoch(model, val_loader, device, args)
        sched.step(va["loss"])
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} (spk-head {va['spk_acc']:.4f}) | "
              f"lr {opt.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f}s")
        history.append({"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"],
                        "val_loss": va["loss"], "val_acc": va["acc"], "val_spk_acc": va["spk_acc"]})
        if va["acc"] > best_acc:
            best_acc, bad = va["acc"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping (no val-acc improvement for {args.patience} epochs)")
                break

    # ---------------- final test with the best checkpoint ----------------
    model.load_state_dict(torch.load(ckpt, map_location=device))
    te = run_epoch(model, test_loader, device, args)
    names = ["Left", "Right"]
    print("\n===== TEST RESULTS (streaming, pairwise-matching decision) =====")
    print(f"Test loss {te['loss']:.4f} | accuracy {te['acc']:.4f} | speaker-head accuracy {te['spk_acc']:.4f}")
    print(classification_report(te["y_true"], te["y_pred"], target_names=names, digits=4))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(te["y_true"], te["y_pred"]))

    per_subject = {}
    for si, s in enumerate(args.subjects):
        m = te["subj"] == si
        if m.any():
            per_subject[s] = float((te["y_true"][m] == te["y_pred"][m]).mean())
    print("\nPer-subject test accuracy:")
    for s, a in per_subject.items():
        print(f"  {s:>4s}: {a:.4f}")
    print(f"  mean : {np.mean(list(per_subject.values())):.4f}  std: {np.std(list(per_subject.values())):.4f}")

    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(args.out_dir, "test_results.json"), "w") as f:
        json.dump({"test_loss": te["loss"], "test_accuracy": te["acc"], "speaker_head_accuracy": te["spk_acc"],
                   "best_val_accuracy": best_acc, "per_subject_accuracy": per_subject,
                   "classification_report": classification_report(te["y_true"], te["y_pred"],
                                                                  target_names=names, output_dict=True),
                   "confusion_matrix": confusion_matrix(te["y_true"], te["y_pred"]).tolist(),
                   "window_sec": args.window_sec, "split_codes": info["split_codes"]}, f, indent=2)
    print(f"\nSaved: {ckpt}, {args.out_dir}/history.json, {args.out_dir}/test_results.json")


if __name__ == "__main__":
    main()
