"""Train Encoder_NODE in stages (each resumes from its own last.pt, starts from the previous stage's best):

    python train.py --stage 0      # self-supervised: forecast the next 0.125 s of EEG (ODEBrain-style)
    python train.py --stage 1      # EEG-speech matching (InfoNCE: attended vs unattended + mismatched)
    python train.py --stage 2      # tracker + slow state, encoder frozen (gate BCE, switch BCE, smoothness)
    python train.py --stage 3      # joint fine-tune at low learning rate
    python train.py --stage 1 --core gru      # ablation: same model with a GRU instead of the CDE
    python train.py --stage 1 --smoke         # 2 steps on a few listens, checks the whole loop

Checkpoints: checkpoints/Encoder_NODE/<core>/stage<k>_{last,best}.pt; history in stage<k>_history.json.
Validation (whole val trials) picks best: stage 0 lowest forecast MSE, stage 1 balanced 1 s matching
accuracy, stages 2-3 balanced tracker gate accuracy.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from data import CropDataset, Store
from evaluate import evaluate_split
from model import System, decision_targets, match_loss, track_loss

TRAINABLE = {
    0: ("enc.", "forecast."),
    1: ("enc.adapter", "enc.front", "enc.init", "enc.ctrl", "enc.to_z0_f", "enc.head_e", "enc.lin_f",
        "enc.func.h_f", "enc.func.g_f", "enc.func.F", "enc.func.lam_f", "enc.gru_f", "enc.dconv", "enc.ssm",
        "tower.", "matcher.", "forecast."),
    2: ("enc.to_z0_a", "enc.func.h_a", "enc.func.g_a", "enc.func.lam_a", "enc.gru_a", "tracker."),
    3: ("",),
}


def select_metric(stage, val):
    return -val["forecast"] if stage == 0 else (val["match_1s"] if stage == 1 else val["gate"])


def step_losses(system, batch, stage):
    out = system.enc(batch["eeg"], batch["subj"])
    loss, logs = 0.0, {}
    if C.FORECAST_W[stage] > 0:
        lf = system.forecast_loss(out, batch["eeg"]).mean()
        loss = loss + C.FORECAST_W[stage] * lf
        logs["forecast"] = lf.item()
    emb = system.speech(batch["sp"]) if stage > 0 else None
    if stage in (1, 3):
        win = int(random.choice(C.TRAIN_WINS_S) * C.MODEL_FS)
        hop = win // 2
        sc_pos = system.matcher(out["e"], emb, win, hop)
        sc_neg = system.matcher(out["e"], system.speech(batch["sp_neg"]), win, hop)
        lm, acc = match_loss(sc_pos, sc_neg, batch["lab"], win, hop, system.matcher.scale())
        loss = loss + lm
        logs.update(match=lm.item(), match_acc=acc)
    if stage in (2, 3):
        _, margin, _, tr = system.decisions(out["e"], emb, out["slow"])
        target, valid, sw = decision_targets(batch["lab"], margin.shape[1])
        lt, parts = track_loss(tr, target, valid, sw)
        loss = loss + lt
        logs.update(parts)
    return loss, logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--core", default=C.CORE, choices=["cde", "cde_raw", "gru", "none", "dconv", "ssm"])
    ap.add_argument("--speech", default=C.SPEECH,
                    help="mel, env, or <name> for cache/Encoder_NODE/speech_<name>.npz (e.g. w2v14)")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--run", default=None, help="checkpoint folder name (default: the core name)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps", type=int, default=C.STEPS_PER_EPOCH)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--init", default=None, help="weights to start from (default: previous stage's best)")
    ap.add_argument("--fresh", action="store_true", help="ignore this stage's last.pt")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    stage = args.stage
    epochs = args.epochs or (1 if args.smoke else C.EPOCHS[stage])
    steps = 2 if args.smoke else args.steps
    batch = args.batch or (4 if args.smoke else C.BATCH[stage])
    lr = args.lr or C.LR[stage]
    C.SEED = args.seed                               # also seeds CropDataset's crop sampler
    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    store = Store(args.speech)
    train_listens, val_listens = store.split("train"), store.split("val")
    if args.smoke:
        train_listens, val_listens = train_listens[::40], val_listens[:4]
    system = System(len(store.subjects), store.n_feat, args.core).to(device)

    ckdir = C.CKPT_DIR / (args.run or args.core)
    ckdir.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if args.smoke else ""
    last, best = ckdir / f"{tag}stage{stage}_last.pt", ckdir / f"{tag}stage{stage}_best.pt"
    hist_path = ckdir / f"{tag}stage{stage}_history.json"

    for n, p in system.named_parameters():
        p.requires_grad = any(n.startswith(pre) for pre in TRAINABLE[stage])
    params = [p for p in system.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=C.LR_FACTOR,
                                                       patience=C.LR_PATIENCE, min_lr=C.LR_MIN)

    start, best_metric, bad, history = 0, -float("inf"), 0, []
    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("finished"):
            print(f"stage {stage} already finished ({last}); best -> {best}")
            return
        system.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        start, best_metric, bad, history = ck["epoch"] + 1, ck["best_metric"], ck["bad"], ck["history"]
        print(f"resumed {last} at epoch {start}")
    else:
        init = Path(args.init) if args.init else (ckdir / f"{tag}stage{stage - 1}_best.pt" if stage > 0 else None)
        if init is not None and init.exists():
            sd, own = torch.load(init, map_location="cpu", weights_only=False)["model"], system.state_dict()
            skip = [k for k, v in sd.items() if k in own and own[k].shape != v.shape]   # e.g. speech tower input
            system.load_state_dict({k: v for k, v in sd.items() if k not in skip}, strict=not skip)
            print(f"initialised from {init}" + (f" (shape changed, left at init: {skip})" if skip else ""))
        elif stage > 0:
            print(f"[warn] no previous-stage checkpoint ({init}); starting stage {stage} from scratch")

    n_train = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in system.parameters())
    print(f"stage {stage} core={args.core}: {n_train:,} trainable / {n_all:,} params, "
          f"{len(train_listens)} train / {len(val_listens)} val listens, crop {C.OUT_S[stage]} s + {C.INIT_S} s init")

    ds = CropDataset(store, train_listens, C.OUT_S[stage], length=steps * batch)
    dl = DataLoader(ds, batch_size=batch, num_workers=0)
    for epoch in range(start, epochs):
        system.train(stage != 2)                     # stage 2: frozen encoder stays in eval mode (no dropout)
        system.tracker.train()
        for m in system.enc.modules():               # cuDNN only runs an RNN backward in training mode
            if isinstance(m, torch.nn.GRU) and m is not system.enc.init.gru:
                m.train()
        t0, logs_sum = time.time(), {}
        for it, b in enumerate(dl):
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            loss, logs = step_losses(system, b, stage)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, C.GRAD_CLIP)
            opt.step()
            for k, v in logs.items():
                logs_sum[k] = logs_sum.get(k, 0.0) + (v if v == v else 0.0)
            if it % 20 == 0:
                print(f"  ep {epoch} it {it:4d} loss {loss.item():.4f} " +
                      " ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)
        train_logs = {k: v / max(len(dl), 1) for k, v in logs_sum.items()}
        val = evaluate_split(system, store, val_listens, device)
        metric = select_metric(stage, val)
        improved = metric > best_metric
        if improved:
            best_metric, bad = metric, 0
        else:
            bad += 1
        sched.step(metric)
        lr_now = opt.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, lr=lr_now, train=train_logs, val=val, seconds=time.time() - t0))
        state = dict(model=system.state_dict(), core=args.core, stage=stage, speech=args.speech, seed=args.seed)
        if improved:
            torch.save(state, best)
        stop = bad >= C.PATIENCE or epoch == epochs - 1
        torch.save(dict(state, opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                        best_metric=best_metric, bad=bad, history=history, finished=stop), last)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=1)
        print(f"epoch {epoch} ({time.time() - t0:.0f} s, lr {lr_now:.1e}) val " +
              " ".join(f"{k} {v:.4f}" for k, v in val.items()) + ("  *best" if improved else ""), flush=True)
        if bad >= C.PATIENCE:
            print(f"early stop: no improvement for {C.PATIENCE} epochs")
            break
    print(f"best -> {best}")


if __name__ == "__main__":
    main()
