"""Train NODE_V2 in stages (each resumes from its own last.pt; starts from --init or the previous stage's best):

    python train.py --stage 0 --time attn --run attn_pre               # masked forecasting (self-supervised)
    python train.py --stage 1 --time attn --run attn_s0 --init <stage0_best.pt>   # EEG-speech matching, 2/4 s
    python train.py --stage 2 --time attn --switch spec --run attn_s0_spec --init <stage1_best.pt>
    python train.py --stage 3 --time attn --switch spec --run attn_s0_spec_probe --init <stage2_best.pt>
    python train.py --stage 3 --probe_eeg 0 --time conv --switch fs --run noeeg_s0_probe   # no-EEG probe baseline
    python train.py --stage 1 --smoke --fresh                          # 2 steps: checks the loop

Stage 0: encoder time branch + forecast head (scalp patches masked in the input, all electrodes forecast).
Stage 1: time branch + speech tower + matcher (InfoNCE on 2 s and 4 s windows) + 0.1 x forecast.
Stage 2: switch branch + hazard head + tracker; time branch frozen (gate BCE + switch BCE + hazard BCE).
Stage 3: fusion probe only; encoder frozen (MSE to the attended talker's log-Mel, mono mixture as input).
Validation picks best: stage 0 forecast MSE, 1 balanced 2 s matching, 2 balanced gate, 3 balanced probe accuracy.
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
from model import (System, decision_targets, ear_loss, electrode_geometry, match_loss, probe_targets, track_loss)

TRAINABLE = {
    0: ("enc.adapter", "enc.time", "enc.gru_f", "forecast."),
    1: ("enc.adapter", "enc.time", "enc.gru_f", "enc.head_e", "enc.ear.", "tower.", "matcher.", "forecast."),
    2: ("enc.switch", "enc.hazard", "tracker."),
    3: ("probe.",),
}
METRIC = {0: "neg_forecast", 1: "stage1", 2: "gate", 3: "probe"}   # stage1 = match 2 s (+ ear 2 s, side-aware)


def mask_patches(eeg, knn, rng):
    """Zero MASK_CENTRES scalp patches of MASK_SIZE neighbouring electrodes per item (causal: space only)."""
    eeg = eeg.clone()
    for b in range(eeg.shape[0]):
        centres = rng.choice(C.N_CH, C.MASK_CENTRES, replace=False)
        eeg[b, np.unique(knn[centres, :C.MASK_SIZE])] = 0.0
    return eeg


def step_losses(system, batch, stage, knn, rng):
    eeg = batch["eeg"]
    if stage == 3:
        with torch.no_grad():
            out = system.enc(eeg, batch["subj"])
        pred = system.probe(batch["aud"][:, 0], out["e_full"], out["haz_full"])[..., system.enc.n0:]
        att, _ = probe_targets(batch["aud"], batch["lab"], system.enc.n0)
        known = (batch["lab"] >= 0)[:, None].float()
        loss = (((pred - att) ** 2) * known).sum() / (known.sum() * C.N_MEL).clamp_min(1)
        return loss, dict(probe_mse=loss.item())
    out = system.enc(mask_patches(eeg, knn, rng) if stage == 0 else eeg, batch["subj"])
    loss, logs = 0.0, {}
    if C.FORECAST_W[stage] > 0:
        lf = system.forecast_loss(out, eeg).mean()
        loss = loss + C.FORECAST_W[stage] * lf
        logs["forecast"] = lf.item()
    if stage == 1:
        win = int(random.choice(C.TRAIN_WINS_S) * C.MODEL_FS)
        hop = win // 2
        sc_pos = system.matcher(out["e"], system.speech(batch["sp"]), win, hop)
        sc_neg = system.matcher(out["e"], system.speech(batch["sp_neg"]), win, hop)
        lm, acc = match_loss(sc_pos, sc_neg, batch["lab"], win, hop, system.matcher.scale())
        loss = loss + lm
        logs.update(match=lm.item(), match_acc=acc)
        if out["ear"] is not None:
            le, ear_acc = ear_loss(out["ear"], batch["lab"])
            loss = loss + C.EAR_W * le
            logs.update(ear=le.item(), ear_acc=ear_acc)
    if stage == 2:
        with torch.no_grad():
            emb = system.speech(batch["sp"])
        ear = out["ear"].detach() if out["ear"] is not None else None
        _, margin, idx, tr = system.decisions(out["e"].detach(), emb, out["slow"], ear)
        target, valid, sw, _ = decision_targets(batch["lab"], margin.shape[1])
        lt, parts = track_loss(tr, out["haz"][:, idx], target, valid, sw)
        loss = loss + lt
        logs.update(parts)
    return loss, logs


def load_init(system, path):
    """Copy every tensor whose name and shape match (switch branch / probe may differ between runs)."""
    sd, own = torch.load(path, map_location="cpu", weights_only=False)["model"], system.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    system.load_state_dict(keep, strict=False)
    fresh = sorted({k.split(".")[0] + "." + k.split(".")[1] for k in own if k not in keep})
    print(f"initialised from {path}; left at init: {fresh or 'nothing'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--time", default="attn", choices=C.TIME_BRANCHES)
    ap.add_argument("--switch", default="spec", choices=C.SWITCH_BRANCHES)
    ap.add_argument("--probe_eeg", type=int, default=1, help="0: fusion probe without EEG (prior baseline)")
    ap.add_argument("--side", default="blind", choices=C.SIDES,
                    help="aware: no mirror / stream-swap augmentation, plus an attended-ear head")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--run", default=None, help="checkpoint folder (default: <time>)")
    ap.add_argument("--init", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps", type=int, default=C.STEPS_PER_EPOCH)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    stage = args.stage
    epochs = args.epochs or (1 if args.smoke else C.EPOCHS[stage])
    steps = 2 if args.smoke else args.steps
    batch = args.batch or (4 if args.smoke else C.BATCH[stage])
    lr = args.lr or C.LR[stage]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    store = Store(need_audio=stage == 3)
    train_listens, val_listens = store.split("train"), store.split("val")
    if args.smoke:
        train_listens, val_listens = train_listens[::40], val_listens[:4]
    system = System(len(store.subjects), store.n_feat, args.time, args.switch, bool(args.probe_eeg),
                    args.side).to(device)
    knn = electrode_geometry()[1]

    run = args.run or args.time
    ckdir = C.CKPT_DIR / run
    ckdir.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if args.smoke else ""
    last, best = ckdir / f"{tag}stage{stage}_last.pt", ckdir / f"{tag}stage{stage}_best.pt"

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
        system.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best_metric, bad, history = ck["epoch"] + 1, ck["best_metric"], ck["bad"], ck["history"]
        rng = np.random.default_rng(args.seed + 1000 * start)
        print(f"resumed {last} at epoch {start}")
    else:
        init = Path(args.init) if args.init else (ckdir / f"{tag}stage{stage - 1}_best.pt" if stage > 0 else None)
        if init is not None and init.exists():
            load_init(system, init)
        elif stage > 0:
            print(f"[warn] no previous-stage checkpoint ({init}); stage {stage} starts from scratch")

    n_train, n_enc = sum(p.numel() for p in params), sum(p.numel() for p in system.enc.parameters())
    print(f"stage {stage} run={run} time={args.time} switch={args.switch} side={args.side} probe_eeg={args.probe_eeg} "
          f"seed={args.seed}: "
          f"{n_train:,} trainable, encoder {n_enc:,}; {len(train_listens)} train / {len(val_listens)} val listens, "
          f"crop {C.WARMUP_S} + {C.OUT_S[stage]} s", flush=True)

    ds = CropDataset(store, train_listens, C.OUT_S[stage], length=steps * batch, seed=args.seed + 1000 * start,
                     side_aware=args.side == "aware")
    dl = DataLoader(ds, batch_size=batch, num_workers=0)
    for epoch in range(start, epochs):
        system.train(stage in (0, 1))
        if stage == 2:
            system.enc.switch.train(); system.enc.hazard.train(); system.tracker.train()
        if stage == 3:
            system.probe.train()
        t0, logs_sum = time.time(), {}
        for it, b in enumerate(dl):
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            loss, logs = step_losses(system, b, stage, knn, rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, C.GRAD_CLIP)
            opt.step()
            for k, v in logs.items():
                logs_sum[k] = logs_sum.get(k, 0.0) + (v if v == v else 0.0)
            if it % 50 == 0:
                print(f"  ep {epoch} it {it:4d} loss {loss.item():.4f} " +
                      " ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)
        train_logs = {k: v / max(len(dl), 1) for k, v in logs_sum.items()}
        val = evaluate_split(system, store, val_listens, device, probe=stage == 3)
        metric = val[METRIC[stage]]
        improved = metric > best_metric
        best_metric, bad = (metric, 0) if improved else (best_metric, bad + 1)
        sched.step(metric)
        lr_now = opt.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, lr=lr_now, train=train_logs, val=val, seconds=time.time() - t0))
        state = dict(model=system.state_dict(), stage=stage, time=args.time, switch=args.switch,
                     probe_eeg=args.probe_eeg, side=args.side, seed=args.seed, run=run)
        if improved:
            torch.save(state, best)
        stop = bad >= C.PATIENCE or epoch == epochs - 1
        torch.save(dict(state, opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch, best_metric=best_metric,
                        bad=bad, history=history, finished=stop), last)
        with open(ckdir / f"{tag}stage{stage}_history.json", "w") as f:
            json.dump(history, f, indent=1)
        print(f"epoch {epoch} ({time.time() - t0:.0f} s, lr {lr_now:.1e}) val " +
              " ".join(f"{k} {v:.4f}" for k, v in val.items()) + ("  *best" if improved else ""), flush=True)
        if bad >= C.PATIENCE:
            print(f"early stop: no improvement for {C.PATIENCE} epochs")
            break
    print(f"best -> {best}")


if __name__ == "__main__":
    main()
