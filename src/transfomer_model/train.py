"""
Train + evaluate the Transformer on AASD attention-switch detection.

Requires: numpy, scipy, torch, scikit-learn  (pip install --break-system-packages
if any are missing in your venv)

Usage:
    python train.py --data_root /path/to/eeg
    python train.py --data_root /path/to/eeg --epochs 50 --batch_size 16
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from transfomer_model.config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DATA_ROOT,
    DEVICE,
    EPOCHS,
    LR,
    NUM_WORKERS,
    RESULTS_DIR,
    SUBJECTS,
    WEIGHT_DECAY,
)
from transfomer_model.dataset import AASDWindowDataset, build_pooled_splits, load_all_subjects
from transfomer_model.transformer_model import EEGTransformer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, all_labels, all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=DATA_ROOT,
                         help="Folder containing S1/, S2/, ... S18/ subfolders")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading subject .mat files ...")
    subj_data = load_all_subjects(data_root=args.data_root, subjects=SUBJECTS)
    print(f"Loaded {len(subj_data)} subjects: {sorted(subj_data.keys())}")

    train_records, val_records, test_records = build_pooled_splits(subj_data)
    print(f"Windows -> train: {len(train_records)}, val: {len(val_records)}, test: {len(test_records)}")

    train_ds = AASDWindowDataset(train_records, subj_data)
    val_ds = AASDWindowDataset(val_records, subj_data)
    test_ds = AASDWindowDataset(test_records, subj_data)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS)

    n_channels = next(iter(subj_data.values()))[0].shape[0]
    model = EEGTransformer(n_channels=n_channels).to(device)
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)

    best_val_acc = 0.0
    history = []
    best_ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        dt = time.time() - t0

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss {train_loss:.4f} train_acc {train_acc:.4f} | "
            f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} | {dt:.1f}s"
        )

        history.append(
            {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
             "val_loss": val_loss, "val_acc": val_acc}
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt_path)

    # ---- Final test evaluation using the best checkpoint (by val accuracy) ----
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    test_loss, test_acc, y_true, y_pred = run_epoch(model, test_loader, criterion, optimizer, device, train=False)

    print("\n===== TEST RESULTS =====")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["Left", "Right"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    with open(os.path.join(RESULTS_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "test_results.json"), "w") as f:
        json.dump(
            {
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "best_val_accuracy": best_val_acc,
                "classification_report": classification_report(
                    y_true, y_pred, target_names=["Left", "Right"], output_dict=True
                ),
                "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            },
            f,
            indent=2,
        )

    print(f"\nSaved best model to {best_ckpt_path}")
    print(f"Saved metrics to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
