"""Train G-DiffSpEx on 2 s windows: score matching on (target, mixture, ECAPA embedding).

    python train.py                       # resumes from checkpoints/diffusion/last.pt if present
    python train.py --fresh               # ignore last.pt
    python train.py --epochs 2 --steps_per_epoch 5 --val_windows 8 --ckpt_dir /tmp/x   # smoke test

Each optimizer step uses BATCH_SIZE x GRAD_ACCUM random 2 s windows (paper: effective batch 48).
Every VAL_EVERY epochs the EMA model is sampled with the full predictor-corrector sampler on a
fixed set of validation windows (alternating L/R targets): val/si_sdr selects best.pt.
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as C
import spec
from dataset import Store, TrainCrops, batch_waves, eval_windows
from extract import extract
from metrics import window_metrics
from model import DiffSpEx, n_params
from sde import OUVESDE


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--steps_per_epoch", type=int, default=C.STEPS_PER_EPOCH)
    p.add_argument("--batch", type=int, default=C.BATCH_SIZE)
    p.add_argument("--accum", type=int, default=C.GRAD_ACCUM)
    p.add_argument("--lr", type=float, default=C.LR)
    p.add_argument("--val_every", type=int, default=C.VAL_EVERY)
    p.add_argument("--val_windows", type=int, default=C.VAL_WINDOWS)
    p.add_argument("--val_steps", type=int, default=C.N_STEPS, help="reverse steps N at validation")
    p.add_argument("--ckpt_dir", type=Path, default=C.CKPT_DIR)
    p.add_argument("--resume", type=Path, default=None, help="checkpoint (default: <ckpt_dir>/last.pt)")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=C.NUM_WORKERS)
    return p.parse_args()


def val_set(store, n):
    wins = eval_windows(store, "val", C.WIN, "alternate", enroll="chunk", seed=C.SEED)
    wins = [w for w in wins if store.src[w["stim"], w["side"], w["start"]:w["start"] + C.WIN].std()
            > C.MIN_REF_RMS]
    return [wins[i] for i in np.linspace(0, len(wins) - 1, min(n, len(wins))).astype(int)]


@torch.no_grad()
def validate(model, store, wins, n_steps, device):
    tgt, itf, emb = batch_waves(store, wins, C.WIN)
    # denoising loss at fixed noise (comparable across epochs)
    g = torch.random.get_rng_state()
    torch.manual_seed(0)
    x0, y, _, _ = spec.to_specs(tgt.to(device), (tgt + itf).to(device))
    vloss = float(model.loss(x0, y, emb.to(device)))
    est = extract(model, tgt + itf, emb, n_steps=n_steps)
    torch.random.set_rng_state(g)
    ms = [window_metrics(e.numpy(), t.numpy(), i.numpy(), with_quality=False)
          for e, t, i in zip(est, tgt, itf)]
    return {"val/loss": vloss,
            "val/si_sdr": float(np.mean([m["si_sdr"] for m in ms])),
            "val/si_sdr_i": float(np.mean([m["si_sdr_i"] for m in ms])),
            "val/acc": float(np.mean([m["correct"] for m in ms])),
            "val/acc_left": float(np.mean([m["correct"] for m, w in zip(ms, wins) if w["side"] == 0] or [np.nan])),
            "val/acc_right": float(np.mean([m["correct"] for m, w in zip(ms, wins) if w["side"] == 1] or [np.nan]))}


def save(path, model, ema, opt, epoch, step, history, best, args):
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                    epoch=epoch, step=step, history=history, best=best,
                    model_kw={}, config={k: getattr(C, k) for k in dir(C) if k.isupper()
                                         and isinstance(getattr(C, k), (int, float, str, tuple, list))},
                    args={k: str(v) for k, v in vars(args).items()}), path)


def main():
    args = parse()
    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.SEED), np.random.seed(C.SEED)

    store = Store()
    model = DiffSpEx(OUVESDE()).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"DiffSpEx score network: {n_params(model) / 1e6:.1f} M parameters; "
          f"train stimuli {len(store.idx('train'))}, val {len(store.idx('val'))}")

    epoch0, step, history, best = 0, 0, [], -1e9
    resume = args.resume or args.ckpt_dir / "last.pt"
    if not args.fresh and resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]), ema.load_state_dict(ck["ema"]), opt.load_state_dict(ck["opt"])
        epoch0, step, history, best = ck["epoch"], ck["step"], ck["history"], ck["best"]
        print(f"resumed {resume} at epoch {epoch0}, step {step}, best {best:.2f}")
    torch.manual_seed(C.SEED + step)

    vwins = val_set(store, args.val_windows)
    loader = DataLoader(TrainCrops(store, length=10 ** 8), batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True, drop_last=True,
                        persistent_workers=args.workers > 0)
    it = iter(loader)

    for epoch in range(epoch0 + 1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        bar = tqdm(range(args.steps_per_epoch), desc=f"epoch {epoch}/{args.epochs}", unit="step",
                   dynamic_ncols=True, mininterval=2)
        for _ in bar:
            lr = args.lr * min(1.0, (step + 1) / C.WARMUP_STEPS)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for _ in range(args.accum):
                tgt, itf, emb = (b.to(device, non_blocking=True) for b in next(it))
                x0, y, _, _ = spec.to_specs(tgt, tgt + itf)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=C.AMP):
                    loss = model.loss(x0, y, emb) / args.accum
                loss.backward()
                tot += float(loss)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            opt.step()
            step += 1
            with torch.no_grad():
                d = min(C.EMA_DECAY, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - d)
            losses.append(tot)
            bar.set_postfix(loss=f"{np.mean(losses[-10:]):.4f}", lr=f"{lr:.1e}", step=step)
            if step % C.LOG_EVERY == 0:
                bar.write(f"  epoch {epoch} step {step}  loss {np.mean(losses[-C.LOG_EVERY:]):.4f}  "
                          f"grad {float(gn):.2f}  lr {lr:.2e}")
        bar.close()

        rec = {"epoch": epoch, "step": step, "train/loss": float(np.mean(losses)),
               "time_s": time.time() - t0}
        if epoch % args.val_every == 0 or epoch == args.epochs:
            rec.update(validate(ema, store, vwins, args.val_steps, device))
        history.append(rec)
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()),
              flush=True)

        if rec.get(C.MONITOR, -1e9) > best:
            best = rec[C.MONITOR]
            save(args.ckpt_dir / "best.pt", model, ema, opt, epoch, step, history, best, args)
            print(f"  new best {C.MONITOR} = {best:.2f} dB -> best.pt")
        save(args.ckpt_dir / "last.pt", model, ema, opt, epoch, step, history, best, args)
        if C.KEEP_EPOCH_CKPTS and epoch % 10 == 0:
            save(args.ckpt_dir / f"epoch{epoch:03d}.pt", model, ema, opt, epoch, step, history, best, args)
            old = sorted(args.ckpt_dir.glob("epoch*.pt"))[:-C.KEEP_EPOCH_CKPTS]
            for f in old:
                f.unlink()
        (args.ckpt_dir / "history.json").write_text(json.dumps(history, indent=1))
        keys = sorted({k for r in history for k in r})
        with open(args.ckpt_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader(), w.writerows(history)


if __name__ == "__main__":
    main()
