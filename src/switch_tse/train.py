"""Two-stage training: first the switching module (switching loss), then the generator (extraction loss).

    python train.py                     # both stages, resumable (Ctrl-C and rerun); finished stages are skipped
    python train.py --stage switch      # Stage 1 only: switching.py until the val switching NLL reaches SW_TARGET_NLL
                                        #   (or stops improving), then export its evidence and refit the filter on
                                        #   validation (switch.py --run SWITCH_RUN)
    python train.py --stage extract     # Stage 2 only: the generator
    python train.py --stage refine      # after Stage 2: fine-tune best.pt with the waveform loss through the frozen DAC
                                        #   decoder (model.refine_losses) -> refine_best.pt (starts as a copy of best.pt)
    python train.py --smoke             # a few steps of each stage (checks the loops, ~2 min)
    python train.py --fresh             # Stage 2: ignore last.pt

Stage 2 (the generator): extract the talker named by the memory, from the mono (loudness-normalised) mixture.

Each step: DAC-encode mixture and target (frozen), flow-matching loss on the standardised latents. Every
EVAL_EVERY epochs: sample the fixed validation crops (8 Euler steps, w = 1), decode, SI-SDR against the target
(16 kHz) and accuracy (closer to the target than to the other talker). best.pt = best validation SI-SDR;
last.pt also keeps the optimizer. History: checkpoints/switch_tse/history.json.
"""
import argparse
import json
import math
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from data import Audio, CropDataset, load_ecapa
from model import FrozenDAC, LatentNorm, MultiResMel, build_generator, flow_loss, refine_losses, sample, si_sdr


@torch.no_grad()
def validate(gen, dac, norm, loader, device):
    from pystoi import stoi
    gen.eval()
    sis, acc, mix_sis, stois = [], [], [], []
    g = torch.Generator(device=device).manual_seed(C.SEED)
    for b in loader:
        mix, tgt, oth, c = (b[k].to(device) for k in ("mix", "target", "other", "c"))
        z_mix = norm(dac.encode(mix))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = sample(gen, z_mix, c, 1.0, generator=g)
        y = dac.decode(norm.inverse(x.float()), mix.shape[-1])
        s_t, s_o = si_sdr(y, tgt), si_sdr(y, oth)
        sis.append(s_t.cpu()); acc.append((s_t > s_o).float().cpu()); mix_sis.append(si_sdr(mix, tgt).cpu())
        yn, tn = y.float().cpu().numpy(), tgt.float().cpu().numpy()
        stois += [stoi(tn[k], yn[k], C.SR) for k in range(len(yn))]
    gen.train()
    sis, acc, mix_sis = torch.cat(sis), torch.cat(acc), torch.cat(mix_sis)
    return dict(si_sdr=float(sis.mean()), si_sdri=float((sis - mix_sis).mean()), acc=float(acc.mean()),
                stoi=float(np.mean(stois)))


def switch_stage(smoke):
    """Stage 1, then its evidence for every listen and the filter refitted on validation (skipped when done)."""
    import switching
    switching.train(smoke)
    if smoke:
        return
    if not (C.CACHE_DIR / f"evidence_{C.SWITCH_RUN}.npz").exists():
        switching.export()
    if not (C.CKPT_DIR / f"filter_{C.SWITCH_RUN}_node.pt").exists():
        subprocess.run([sys.executable, "switch.py", "--run", C.SWITCH_RUN, "--evidence", "node"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "switch", "extract", "refine"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    if args.stage in ("all", "switch"):
        print("=== Stage 1: switching", flush=True)
        switch_stage(args.smoke)
    if args.stage in ("all", "extract"):
        print("=== Stage 2: extraction", flush=True)
        extract_stage(args)
    if args.stage == "refine":
        print("=== Refine: waveform loss through the frozen DAC decoder", flush=True)
        refine_stage(args)


def refine_stage(args):
    torch.manual_seed(C.SEED + 1)
    device = "cuda"
    pre = "smoke_" if args.smoke else ""
    last, best_path, hist_path = (C.CKPT_DIR / f"{pre}refine_{n}" for n in ("last.pt", "best.pt", "history.json"))
    audio, ecapa = Audio(("train", "val")), load_ecapa()
    steps = 3 if args.smoke else C.STEPS_PER_EPOCH
    train_dl = DataLoader(CropDataset(audio, audio.split("train"), ecapa, steps * C.BATCH_SIZE, seed=C.SEED + 1),
                          C.BATCH_SIZE, num_workers=4, drop_last=True, persistent_workers=True)
    val_dl = DataLoader(CropDataset(audio, audio.split("val"), ecapa, 8 if args.smoke else C.N_VAL_CROPS, train=False),
                        C.BATCH_SIZE, num_workers=0)
    dac, norm, mel = FrozenDAC(device), LatentNorm().to(device), MultiResMel().to(device)
    gen = build_generator().to(device)
    opt = torch.optim.AdamW(gen.parameters(), lr=C.REFINE_LR, weight_decay=C.WEIGHT_DECAY)
    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        epoch, best, bad, history = ck["epoch"], ck["best"], ck["bad"], ck["history"]
        print(f"resumed refine: epoch {epoch}, best val SI-SDR {best:+.2f} dB")
    else:
        gen.load_state_dict(torch.load(C.CKPT_DIR / "best.pt", map_location="cpu", weights_only=False)["model"])
        rec = dict(epoch=0, **validate(gen, dac, norm, val_dl, device))
        epoch, best, bad, history = 0, rec["si_sdr"], 0, [rec]
        torch.save(dict(model=gen.state_dict(), epoch=0, best=best), best_path)      # the v2 model, as the start
        print("start (v2 best.pt)  " + "  ".join(f"{k} {v:.4g}" for k, v in rec.items() if k != "epoch"), flush=True)
    max_epochs = 1 if args.smoke else C.REFINE_EPOCHS
    while epoch < max_epochs and bad < C.REFINE_PATIENCE:
        t0, fl, wl = time.time(), [], []
        for b in train_dl:
            mix, tgt, c, has_c = (b[k].to(device, non_blocking=True) for k in ("mix", "target", "c", "has_c"))
            with torch.no_grad():
                z_mix, z_tgt = norm(dac.encode(torch.cat([mix, tgt]))).chunk(2)
            flow, wave = refine_losses(gen, dac, norm, mel, z_mix, z_tgt, tgt, c, has_c)
            loss = flow + C.REFINE_W * wave
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), C.GRAD_CLIP)
            opt.step()
            fl.append(flow.item()); wl.append(wave.item())
        epoch += 1
        rec = dict(epoch=epoch, flow=float(np.mean(fl)), wave=float(np.mean(wl)), sec=time.time() - t0)
        if epoch % C.EVAL_EVERY == 0 or args.smoke:
            rec.update(validate(gen, dac, norm, val_dl, device))
            if rec["si_sdr"] > best:
                best, bad = rec["si_sdr"], 0
                torch.save(dict(model=gen.state_dict(), epoch=epoch, best=best), best_path)
            else:
                bad += 1
        history.append(rec)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best, bad=bad,
                        history=history), last)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=1)
    print(f"refine done: epoch {epoch}, best val SI-SDR {best:+.2f} dB -> {best_path}")


def extract_stage(args):
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = "cuda"
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    pre = "smoke_" if args.smoke else ""
    last, best_path, hist_path = (C.CKPT_DIR / f"{pre}{n}" for n in ("last.pt", "best.pt", "history.json"))

    audio, ecapa = Audio(("train", "val")), load_ecapa()
    steps = 4 if args.smoke else C.STEPS_PER_EPOCH
    train_ds = CropDataset(audio, audio.split("train"), ecapa, steps * C.BATCH_SIZE)
    val_ds = CropDataset(audio, audio.split("val"), ecapa, 8 if args.smoke else C.N_VAL_CROPS, train=False)
    train_dl = DataLoader(train_ds, C.BATCH_SIZE, num_workers=4, drop_last=True, persistent_workers=True)
    val_dl = DataLoader(val_ds, C.BATCH_SIZE, num_workers=0)   # no worker processes: a full disk once hung them

    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    gen = build_generator().to(device)
    print(f"generator: {sum(p.numel() for p in gen.parameters()) / 1e6:.1f} M parameters; DAC delay {dac.delay}")
    opt = torch.optim.AdamW(gen.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / C.WARMUP_STEPS))
    epoch, best, bad, history = 0, -math.inf, 0, []
    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        epoch, best, bad, history = ck["epoch"], ck["best"], ck["bad"], ck["history"]
        print(f"resumed from {last.name}: epoch {epoch}, best val SI-SDR {best:+.2f} dB")

    max_epochs = 1 if args.smoke else C.EPOCHS
    while epoch < max_epochs and bad < C.PATIENCE:
        t0, losses = time.time(), []
        for b in train_dl:
            mix, tgt, c, has_c = (b[k].to(device, non_blocking=True) for k in ("mix", "target", "c", "has_c"))
            with torch.no_grad():
                z = norm(dac.encode(torch.cat([mix, tgt])))
                z_mix, z_tgt = z.chunk(2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = flow_loss(gen, z_mix, z_tgt, c, has_c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), C.GRAD_CLIP)
            opt.step(); sched.step()
            losses.append(loss.item())
        epoch += 1
        rec = dict(epoch=epoch, loss=float(np.mean(losses)), lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        if epoch % C.EVAL_EVERY == 0 or args.smoke:
            rec.update(validate(gen, dac, norm, val_dl, device))
            if rec["si_sdr"] > best:
                best, bad = rec["si_sdr"], 0
                torch.save(dict(model=gen.state_dict(), epoch=epoch, best=best), best_path)
            else:
                bad += 1
        history.append(rec)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                        best=best, bad=bad, history=history), last)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=1)
    print(f"done: epoch {epoch}, best val SI-SDR {best:+.2f} dB -> {best_path}")


if __name__ == "__main__":
    main()
