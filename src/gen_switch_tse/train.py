"""Train one stage (spec section 8). Each stage resumes from its own last.pt and starts from the earlier stages' best.

    python train.py --stage 0                 # separator, PIT SI-SDR on remixed AASD talkers (no EEG)
    python train.py --stage 1                 # semantic + acoustic generators, oracle conditioning (no EEG)
    python train.py --stage 2                 # EEG branch + gate through the frozen generators (AASD listens)
    python train.py --stage 3 [--tune_sep]    # joint fine-tuning at a low learning rate
    python train.py --stage 2 --smoke --fresh # 2 steps + 2 validation crops: checks the loop (smoke_* files)

Checkpoints: checkpoints/gen_switch_tse/stage<k>_{best,last}.pt hold only the parts trained in that stage; the
optimizer state lives only in last.pt and is dropped when the stage finishes.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from data import Audio, ListenDataset, RemixDataset, load_extra, load_listens, split_stimuli
from model import STAGE_PARTS, Frozen, System, restore, stage0_loss, stage1_loss, stage2_loss

HP = {  # batch, lr, epochs, steps per epoch, crop seconds
    0: (C.SEP_BATCH, C.SEP_LR, C.SEP_EPOCHS, C.SEP_STEPS, C.SEP_CROP_S),
    1: (C.GEN_BATCH, C.GEN_LR, C.GEN_EPOCHS, C.GEN_STEPS, C.GEN_WIN_S),
    2: (C.EEG_BATCH, C.EEG_LR, C.EEG_EPOCHS, C.EEG_STEPS, C.CROP_S),
    3: (C.EEG_BATCH, C.JOINT_LR, C.JOINT_EPOCHS, C.JOINT_STEPS, C.CROP_S),
}


def loss_fn(stage, system, fz, b, tune_sep, augment=True):
    if stage == 0:
        return stage0_loss(system, fz, b)
    if stage == 1:
        return stage1_loss(system, fz, b, augment)
    return stage2_loss(system, fz, b, C.GAMMA if stage == 2 else C.GAMMA_JOINT, tune_sep and stage == 3)


def val_metric(stage, logs):
    """Higher is better."""
    if stage == 0:
        return logs["si_sdr"]
    if stage == 1:
        return -(logs["sem"] + logs["flow"])
    if stage == 2:
        return logs["gate_acc"]
    g = C.GAMMA_JOINT
    return logs["gate_acc"] - g["sem"] * logs["sem"] - g["flow"] * logs["flow"]


@torch.no_grad()
def validate(stage, system, fz, dl, device, tune_sep):
    system.eval()
    acc = {}
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=stage > 0 and device == "cuda"):
            _, logs = loss_fn(stage, system, fz, b, tune_sep, augment=False)
        for k, v in logs.items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.nanmean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--tune_sep", action="store_true", help="stage 3: also fine-tune the separator")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    stage = args.stage
    batch, lr, epochs, steps, crop_s = HP[stage]
    batch, lr = args.batch or (2 if args.smoke else batch), args.lr or lr
    epochs, steps = (1, 2) if args.smoke else (args.epochs or epochs, args.steps or steps)
    n_val = 2 if args.smoke else C.N_VAL
    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if args.smoke else ""
    last, best = C.CKPT_DIR / f"{tag}stage{stage}_last.pt", C.CKPT_DIR / f"{tag}stage{stage}_best.pt"

    # ---- data
    listens = load_listens()
    if stage <= 1:
        tr_audio, va_audio = Audio(split_stimuli(listens, "train")), Audio(split_stimuli(listens, "val"))
        extra = load_extra()
        ds = RemixDataset(tr_audio, crop_s, steps * batch, seed=C.SEED, with_target=stage == 1, extra=extra)
        vds = RemixDataset(va_audio, crop_s, n_val, seed=C.SEED + 1, with_target=stage == 1, fixed=True)
    else:
        tr = [l for l in listens if l["split"] == "train"]
        va = [l for l in listens if l["split"] == "val"]
        if args.smoke:
            tr, va = tr[::50], va[:4]
        audio = Audio(split_stimuli(listens, "train") + split_stimuli(listens, "val"))
        ds = ListenDataset(tr, audio, crop_s, steps * batch, seed=C.SEED)
        vds = ListenDataset(va, audio, crop_s, n_val, seed=C.SEED + 1, train=False, fixed=True)
    dl = DataLoader(ds, batch_size=batch, num_workers=0)
    vdl = DataLoader(vds, batch_size=batch, num_workers=0)

    # ---- model
    system = System(load_node=stage >= 2).to(device)
    fz = None
    if stage >= 1:
        cached = (C.CACHE_DIR / "kmeans.npy").exists() and (C.CACHE_DIR / "latent_stats.npz").exists()
        if not cached and not args.smoke:
            raise FileNotFoundError(f"{C.CACHE_DIR}: run python data.py first")
        rnd = None if cached else (np.random.randn(C.N_CLUSTERS, C.SSL_DIM), (np.zeros(C.LATENT_DIM), np.ones(C.LATENT_DIM)))
        fz = Frozen(device, centroids=None if cached else rnd[0], stats=None if cached else rnd[1])
    parts = STAGE_PARTS[stage] + (("sep",) if stage == 3 and args.tune_sep else ())
    params = system.set_trainable(parts)
    enc = [p for n, p in system.named_parameters() if p.requires_grad and n.startswith("gate.enc.")]
    rest = [p for n, p in system.named_parameters() if p.requires_grad and not n.startswith("gate.enc.")]
    groups = [dict(params=rest, lr=lr)] + ([dict(params=enc, lr=lr * C.ENC_LR_MULT)] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=C.WEIGHT_DECAY)
    total = epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / C.WARMUP_STEPS) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))

    start, best_metric, bad, history = 0, -float("inf"), 0, []
    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("finished"):
            print(f"stage {stage} already finished ({last}); best -> {best}")
            return
        restore(system, stage - 1)
        system.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best_metric, bad, history = ck["epoch"] + 1, ck["best_metric"], ck["bad"], ck["history"]
        ds.rng = np.random.default_rng(C.SEED + 1000 * start)
        print(f"resumed {last} at epoch {start}")
    elif stage > 0:
        restore(system, stage - 1)
    n_tr = sum(p.numel() for p in params)
    print(f"stage {stage}: parts {parts}, {n_tr / 1e6:.2f} M trainable, batch {batch}, lr {lr}, "
          f"{epochs} x {steps} steps, crop {crop_s} s, {len(vds)} val crops", flush=True)

    for epoch in range(start, epochs):
        system.train()
        t0, sums = time.time(), {}
        for it, b in enumerate(dl):
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=stage > 0 and device == "cuda"):
                loss, logs = loss_fn(stage, system, fz, b, args.tune_sep)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, C.GRAD_CLIP)
            opt.step()
            sched.step()
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + (v if v == v else 0.0)
            if it % 50 == 0:
                print(f"  ep {epoch} it {it:4d} loss {loss.item():.4f} " +
                      " ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)
        val = validate(stage, system, fz, vdl, device, args.tune_sep)
        metric = val_metric(stage, val)
        improved = metric > best_metric
        best_metric, bad = (metric, 0) if improved else (best_metric, bad + 1)
        history.append(dict(epoch=epoch, train={k: v / max(len(dl), 1) for k, v in sums.items()}, val=val,
                            metric=metric, seconds=time.time() - t0))
        state = dict(model=system.part_state(parts), stage=stage, parts=parts, epoch=epoch)
        if improved:
            torch.save(dict(state, best=metric), best)
        done = bad >= C.PATIENCE or epoch == epochs - 1
        torch.save(dict(state, best_metric=best_metric, bad=bad, history=history, finished=done,
                        **({} if done else dict(opt=opt.state_dict(), sched=sched.state_dict()))), last)
        (C.CKPT_DIR / f"{tag}stage{stage}_history.json").write_text(json.dumps(history, indent=1))
        print(f"epoch {epoch}: val " + " ".join(f"{k} {v:.4f}" for k, v in val.items()) +
              f" | metric {metric:.4f}{' *' if improved else ''} | {time.time() - t0:.0f} s", flush=True)
        if done:
            break
    print(f"stage {stage} done: best metric {best_metric:.4f} -> {best}")


if __name__ == "__main__":
    main()
