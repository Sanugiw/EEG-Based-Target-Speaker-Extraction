"""direction_aad's ear decoder as the ear of switch_tse's Option A (side map learned), no participant adapter.

    python direar.py --smoke            # 2 epochs on a few listens
    python direar.py                    # train on the train listens (resumable), early stop on validation balanced accuracy
    python direar.py --export           # evidence_direar.npz (sidemap.py / evaluate.py --switch sidemap, SWITCH_TSE_SIDEMAP_TAG=direar)

Model = src/direction_aad's NodeEarDecoder without the adapter, on this folder's EEG cache and split: conv fast path ->
GRU -> NODE_V2's EarHead (signed left - right band power over the mirrored pairs + the fast state); frame-level BCE
against the attended ear on 12 s crops (2 s warm-up unscored); best epoch by validation balanced accuracy. The ear score
at a decision is the trailing 0.5 s mean of the frame logits (direction_aad's retained setting). Margin, hazard and the
filter's other inputs are copied from the existing side-aware evidence (evidence_sidemap.npz): only `ear` changes.
Sign: > 0 = right ear.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
import switch as S
from eeg import ConvTime, EarHead, EEGStore, HOP, N0, WIN

CROP = 12 * C.MODEL_FS
POOL = C.MODEL_FS // 2                                          # 0.5 s trailing mean of the frame logits
EPOCHS, BATCH, LR, PATIENCE = 35, 16, 1e-3, 10
TAG = "direar"
CK = C.CKPT_DIR / f"{TAG}.pt"
EV_SRC = C.CACHE_DIR / "evidence_sidemap.npz"
EV_OUT = C.CACHE_DIR / f"evidence_{TAG}.npz"


class DirEar(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = ConvTime()
        self.gru_f = nn.GRU(C.K_CTRL, C.D_FAST, batch_first=True)
        self.ear = EarHead()

    def forward(self, eeg):                                     # (B, 62, T128) -> (B, T64) logits, > 0 = right ear
        zf, _ = self.gru_f(self.time(eeg))
        return self.ear(eeg, zf)


def frame_labels(l):                                            # right ear = 1, unknown = -1, at 64 Hz
    return l["labels"][1::2].astype(np.float32) * 1.0


def get_eeg(store, l):
    return store.eeg[l["subject"]][l["trial"]].astype(np.float32)


@torch.no_grad()
def decisions(model, store, listens, device, mirror=False):
    """-> per listen: ear score per decision (trailing 0.5 s mean at the end of each 0.25 s step) on the 2 s-window grid."""
    model.eval()
    perm = torch.tensor(C.MIRROR_PERM, device=device) if mirror else None
    out = []
    for i in range(0, len(listens), 12):
        eeg = torch.from_numpy(np.stack([get_eeg(store, l) for l in listens[i:i + 12]])).to(device)
        if mirror:
            eeg = eeg[:, perm]
        logit = model(eeg)
        n_dec = (logit.shape[1] - N0 - WIN) // HOP + 1
        end = N0 + torch.arange(n_dec, device=device) * HOP + WIN           # exclusive end frame of each decision
        idx = end[:, None] - 1 - torch.arange(POOL, device=device)[None]
        out += list(logit[:, idx].mean(-1).float().cpu().numpy())
    return out


def balanced(scores, listens):
    from eeg import decision_targets
    pred, true = [], []
    for sc, l in zip(scores, listens):
        lab = torch.from_numpy(l["labels"][N0 * 2::2][None].astype(np.int64))
        target, valid = decision_targets(lab, len(sc))               # fraction attended to stream 0 = left
        t, v = target[0].numpy(), valid[0].numpy() & ((target[0].numpy() < 0.2) | (target[0].numpy() > 0.8))
        pred.append(sc[v] > 0), true.append(t[v] < 0.5)               # right = 1
    pred, true = np.concatenate(pred), np.concatenate(true)
    a, b = (pred[true]).mean(), (~pred[~true]).mean()
    return float((a + b) / 2), float(a), float(b), int(len(true))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(C.SEED)
    rng = np.random.default_rng(C.SEED)
    listens = S.load_listens()
    store = EEGStore(listens)
    train, val, test = ([l for l in listens if l["split"] == s] for s in ("train", "val", "test"))
    model = DirEar().to(dev)
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if not a.export:
        epochs, ntrain, nval = (2, 32, 8) if a.smoke else (EPOCHS, len(train), len(val))
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-5, mode="max")
        best, best_ep = -1.0, 0
        for ep in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            order = rng.permutation(len(train))[:ntrain]
            for b in range(0, len(order), BATCH):
                xs, ys = [], []
                for k in order[b:b + BATCH]:
                    l = train[k]
                    f0 = int(rng.integers(0, 3840 - CROP + 1))
                    xs.append(get_eeg(store, l)[:, 2 * f0:2 * (f0 + CROP)])
                    ys.append(frame_labels(l)[f0:f0 + CROP])
                x, y = torch.from_numpy(np.stack(xs)).to(dev), torch.from_numpy(np.stack(ys)).to(dev)
                score = model(x)[:, N0:]
                y = y[:, N0:]
                known = (y >= 0).float()
                loss = (F.binary_cross_entropy_with_logits(score, y.clamp_min(0), reduction="none") * known).sum() \
                    / known.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            bal = balanced(decisions(model, store, val[:nval], dev), val[:nval])
            sched.step(bal[0])
            tag = ""
            if bal[0] > best:
                best, best_ep, tag = bal[0], ep, " best"
                if not a.smoke:
                    torch.save(dict(model=model.state_dict(), epoch=ep, val_bal=best), CK)
            print(f"epoch {ep:02d} loss {loss.item():.3f} val balanced {bal[0]:.3%} (R {bal[1]:.3f} L {bal[2]:.3f}, "
                  f"n {bal[3]}) {time.time() - t0:.0f}s{tag}", flush=True)
            if ep - best_ep >= PATIENCE:
                break
        if a.smoke:
            return
    model.load_state_dict(torch.load(CK, map_location=dev)["model"])
    res = {}
    for name, ls in (("train", train), ("val", val), ("test", test)):
        res[name] = dict(zip(("balanced", "right", "left", "n"), balanced(decisions(model, store, ls, dev), ls)))
    res["test_mirrored_eeg"] = dict(zip(("balanced", "right", "left", "n"),
                                        balanced(decisions(model, store, test, dev, mirror=True), test)))
    print(json.dumps(res, indent=1))
    (C.OUT_DIR / f"{TAG}_ear.json").write_text(json.dumps(res, indent=1))
    if a.export:
        src = np.load(EV_SRC)
        out = {k: src[k] for k in src.files}
        sc = decisions(model, store, listens, dev)
        for l, e in zip(listens, sc):
            key = f"{l['subject']}_t{l['trial']}"
            assert out[f"{key}__ear"].shape == e.shape, (key, out[f"{key}__ear"].shape, e.shape)
            out[f"{key}__ear"] = e.astype(np.float32)
        np.savez(EV_OUT, **out)
        print(f"-> {EV_OUT}")


if __name__ == "__main__":
    main()
