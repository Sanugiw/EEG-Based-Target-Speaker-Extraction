"""Train the side-aware FCTNet-style encoder (one stage, NODE_V2's losses).

    python train.py             # resumable from checkpoints/fctside/last.pt (Ctrl-C, rerun)
    python train.py --smoke     # a few steps + validation on 8 listens (~1 min)

Loss per 16 s crop of the training listens (2 s EEG warm-up before each):
    matching   InfoNCE per 2 s / 4 s window (purity >= 0.8): attended talker vs unattended (same time) + both
               talkers >= 4 s away, on the loudness-normalised Mel; streams swapped at random (the stream label
               flips, the ear label does not), so the matcher cannot use order or loudness to find the side
    ear        BCE of the ear logit against the attended ear, weight EAR_W
    hazard     BCE of the hazard logit against +-5 s triangles around each switch, weight HAZ_W (trunk detached)
No hemisphere mirroring (side-aware). best.pt = best validation matching accuracy (the signal Option A lacks);
early stopping after PATIENCE epochs without improvement.
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, get_worker_info

import config as C
from data import Crops, Store, load_listens
from evaluate import metrics, run_listens
from model import FCTSide, ear_loss, match_loss, switch_triangles


def _reseed(_):
    info = get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2 ** 32)


def step(net, b, device):
    eeg, sp, sp_neg, lab, ear, subj = (b[k].to(device, non_blocking=True)
                                       for k in ("eeg", "sp", "sp_neg", "lab", "ear", "subj"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net.enc(eeg, subj)
    e = out["e"].float()
    win = int(random.choice(C.TRAIN_WINS_S) * C.MODEL_FS)
    hop = win // 2
    sc_pos = net.matcher(e, net.speech(sp), win, hop)
    sc_neg = net.matcher(e, net.speech(sp_neg), win, hop)
    lm, acc = match_loss(sc_pos, sc_neg, lab, win, hop, net.matcher.scale())
    le, ear_acc = ear_loss(out["ear"].float(), ear)
    lh = F.binary_cross_entropy_with_logits(out["haz"].float(), switch_triangles(ear))
    return lm + C.EAR_W * le + C.HAZ_W * lh, dict(match=lm.item(), match_acc=acc, ear=le.item(), ear_acc=ear_acc,
                                                  hazard=lh.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(C.SEED); random.seed(C.SEED)
    device = "cuda"
    listens = load_listens()
    store = Store(listens)
    train_l = [l for l in listens if l["split"] == "train"]
    val_l = [l for l in listens if l["split"] == "val"][:8 if args.smoke else None]
    net = FCTSide(len(store.subjects)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=C.LR_FACTOR, patience=C.LR_PATIENCE,
                                                       min_lr=C.LR_MIN)
    ck_dir = C.CKPT_DIR / ("smoke" if args.smoke else "")
    ck_dir.mkdir(parents=True, exist_ok=True)
    epoch, best, bad, hist = 0, -1.0, 0, []
    if (ck_dir / "last.pt").exists() and not args.smoke:
        ck = torch.load(ck_dir / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        epoch, best, bad, hist = ck["epoch"], ck["best"], ck["bad"], ck["hist"]
        print(f"resumed at epoch {epoch}, best val matching {100 * best:.1f} %")
    steps = 5 if args.smoke else C.STEPS_PER_EPOCH
    max_epochs = 1 if args.smoke else C.EPOCHS
    print(f"{len(train_l)} train / {len(val_l)} val listens; encoder "
          f"{sum(p.numel() for p in net.enc.parameters()) / 1e6:.2f} M parameters", flush=True)
    while epoch < max_epochs and bad < C.PATIENCE:
        t0, logs = time.time(), []
        loader = DataLoader(Crops(store, train_l, steps * C.BATCH, seed=C.SEED + epoch), batch_size=C.BATCH,
                            num_workers=4, worker_init_fn=_reseed, pin_memory=True)
        net.train()
        for b in loader:
            loss, lg = step(net, b, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), C.GRAD_CLIP)
            opt.step()
            logs.append(lg)
        epoch += 1
        m = metrics(run_listens(net, store, val_l, device))
        score = m["match"]["balanced"]
        sched.step(score)
        rec = {k: float(np.nanmean([d[k] for d in logs])) for k in logs[0]}
        rec.update(epoch=epoch, val_match=score, val_match_right=m["match"]["attend_right"],
                   val_ear=m["ear"]["balanced"], val_ear_2s=m["ear_2s"]["balanced"],
                   lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        hist.append(rec)
        if score > best:
            best, bad = score, 0
            torch.save(dict(model=net.state_dict(), epoch=epoch, best=best, n_subjects=len(store.subjects)),
                       ck_dir / "best.pt")
        else:
            bad += 1
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                        best=best, bad=bad, hist=hist), ck_dir / "last.pt")
        with open(ck_dir / "history.json", "w") as f:
            json.dump(hist, f, indent=1)
        print(f"epoch {epoch}  match {rec['match']:.3f} (train acc {rec['match_acc']:.3f})  ear {rec['ear']:.3f} "
              f"(train acc {rec['ear_acc']:.3f})  hazard {rec['hazard']:.3f}  | val match {100 * score:.1f} % "
              f"(R {100 * m['match']['attend_right']:.1f})  val ear {100 * m['ear']['balanced']:.1f} % / 2 s "
              f"{100 * m['ear_2s']['balanced']:.1f} %  lr {rec['lr']:.1e}  {rec['sec']:.0f} s", flush=True)
    print(f"done: epoch {epoch}, best val matching {100 * best:.1f} % -> {ck_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
