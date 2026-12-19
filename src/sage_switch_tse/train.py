"""Training of the SAGE switch detector (stage 1) and of the filter around it (stages 2-3).

SAGE trains in three stages (separator on audio -> EEG modules with the rest frozen -> end-to-end, small lr). Here the
separator is switch_tse's generator and stays untouched, so the stages become:
  1  detector   EEG -> p_sw, supervised with soft switch bumps, cross-stimulus validation for early stopping
  2  filter     detector frozen; fit the stay/switch filter scalars + soft gate on the VALIDATION listens (as switch_tse)
  3  finetune   detector unfrozen at lr_ft, loss = BCE_sw + filter NLL on the training listens (filter scalars frozen)
    python train.py --stage detector --seed 0
    python train.py --stage all               # detector x seeds, then filter (+ finetune with --finetune)
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.dont_write_bytecode = True
import config as C
import data as D
from model import SwitchDetector, smooth_unc, switch_losses

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FR = C.EEG_FS // C.POOL                                          # 16 Hz output frames


def frame_targets(listens):
    n = C.TRIAL_SAMPLES // C.POOL
    t = (np.arange(n) + 1) / FR
    out = []
    for l in listens:
        y = np.zeros(n, np.float32)
        for s in l["switch_t"]:
            y = np.maximum(y, np.exp(-0.5 * ((t - s - C.SW_LAG_S) / C.SW_SIGMA_S) ** 2))
        out.append(y)
    return torch.from_numpy(np.stack(out))


def ear_targets(listens):
    """(N, 480) fraction of each 16 Hz frame attended LEFT and 'labelled' mask (segment side 0 = left talker)."""
    n = C.TRIAL_SAMPLES // C.POOL
    y, v = [], []
    for l in listens:
        lab = l["labels"][:n * C.POOL].reshape(n, C.POOL)
        known = (lab >= 0).mean(1)
        y.append(((lab == 0).mean(1) / np.maximum(known, 1e-6)).astype(np.float32)); v.append((known > 0.5).astype(np.float32))
    return torch.from_numpy(np.stack(y)), torch.from_numpy(np.stack(v))


def augment(x, gen):
    B = x.shape[0]
    flip = torch.rand(B, device=x.device, generator=gen) < C.AUG_MIRROR_P            # hemisphere mirror: a switch stays a switch
    x = torch.where(flip[:, None, None], x[:, torch.as_tensor(C.MIRROR_PERM, device=x.device)], x)
    keep = (torch.rand(B, C.N_CH, 1, device=x.device, generator=gen) > C.AUG_CHDROP).float()
    return x * keep + C.AUG_NOISE * torch.randn(x.shape, device=x.device, generator=gen), flip


@torch.no_grad()
def predict_frames(model, eeg, bs=8):
    model.eval()
    return torch.cat([torch.sigmoid(model(eeg[i:i + bs].to(DEV).float())[:, 0]).cpu() for i in range(0, len(eeg), bs)])


def val_ap(model, eeg, y):
    p = predict_frames(model, eeg)
    k0 = 4 * FR
    return float(average_precision_score((y[:, k0:] > 0.5).numpy().ravel(), p[:, k0:].numpy().ravel()))


def train_detector(seed, listens, eeg_all, verbose=True, tag=None):
    tag = tag or f"s{seed}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    idx = {s: [i for i, l in enumerate(listens) if l["split"] == s] for s in ("train", "val", "test")}
    X = torch.from_numpy(eeg_all[idx["train"]]).to(DEV)                          # fp16 on the GPU
    Y = frame_targets([listens[i] for i in idx["train"]]).to(DEV)
    EY, EV = (z.to(DEV) for z in ear_targets([listens[i] for i in idx["train"]]))
    Xv, Yv = torch.from_numpy(eeg_all[idx["val"]]), frame_targets([listens[i] for i in idx["val"]])
    model = SwitchDetector().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, C.LR, total_steps=C.EPOCHS * C.STEPS, pct_start=0.1)
    crop = int(C.CROP_S * C.EEG_FS)
    best, bad, hist = -1, 0, []
    ck = C.CKPT_DIR / f"detector_{tag}.pt"
    for ep in range(C.EPOCHS):
        model.train()
        t0, tot = time.time(), np.zeros(3)
        for _ in range(C.STEPS):
            b = torch.randint(0, X.shape[0], (C.BATCH,), device=DEV, generator=gen)
            s = torch.randint(0, (C.TRIAL_SAMPLES - crop) // C.POOL + 1, (C.BATCH,), device=DEV, generator=gen) * C.POOL
            bl, sl = b.tolist(), s.tolist()
            x, flip = augment(torch.stack([X[bi, :, si:si + crop] for bi, si in zip(bl, sl)]).float(), gen)
            fr = torch.stack([Y[bi, si // C.POOL: si // C.POOL + crop // C.POOL] for bi, si in zip(bl, sl)])
            ey = torch.stack([EY[bi, si // C.POOL: si // C.POOL + crop // C.POOL] for bi, si in zip(bl, sl)])
            ev_ = torch.stack([EV[bi, si // C.POOL: si // C.POOL + crop // C.POOL] for bi, si in zip(bl, sl)])
            ey = torch.where(flip[:, None], 1 - ey, ey)                     # mirrored EEG = left/right swapped
            outs = [model(x) for _ in range(C.MC_TRAIN)]
            logits = [o[:, 0] for o in outs]
            ear = sum((torch.nn.functional.binary_cross_entropy_with_logits(o[:, 1], ey, reduction="none") * ev_).sum() / ev_.sum()
                      for o in outs) / len(outs)
            bce = sum(switch_losses(lg, fr)[0] for lg in logits) / len(logits)
            tv = switch_losses(logits[0], fr)[1]
            sm = smooth_unc([torch.sigmoid(lg) for lg in logits])
            loss = bce + C.GAMMA_TV * tv + C.GAMMA_UNC * sm + C.EAR_W * ear
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += [loss.item(), bce.item(), tv.item()]
        ap = val_ap(model, Xv, Yv)
        hist.append(dict(epoch=ep, loss=tot[0] / C.STEPS, val_ap=ap))
        if verbose:
            print(f"  seed {seed} ep {ep:2d}  loss {tot[0] / C.STEPS:.4f}  val AP {ap:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if ap > best:
            best, bad = ap, 0
            C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ck)
        else:
            bad += 1
            if bad >= C.PATIENCE:
                break
    (C.OUT_DIR / f"detector_{tag}_history.json").write_text(json.dumps(dict(best_val_ap=best, history=hist)))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="detector", choices=["detector", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        C.EPOCHS, C.STEPS = 1, 3
    C.OUT_DIR.mkdir(exist_ok=True)
    listens = D.load_listens()
    eeg = D.load_eeg(listens)
    for sd in ([a.seed] if a.stage == "detector" else range(a.seeds)):
        print(f"detector seed {sd}: best val AP {train_detector(sd, listens, eeg):.4f}", flush=True)
