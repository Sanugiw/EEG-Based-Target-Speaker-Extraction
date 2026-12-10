"""Training: the two-lane generator, then the cleaner (design steps B and C). Resumable (Ctrl-C and rerun).

    python train.py --stage gen          # generator, warm start from switch_tse v2 refine_best.pt
    python train.py --stage cleaner      # cache generator outputs, then train the cleaner (generator frozen)
    python train.py --smoke [--tiny]     # a few steps of both stages (--tiny: small random generator, ~1 GB GPU)

Generator: each step makes 4 s training crops (data.Crops), DAC-encodes mixture and both voices (frozen), and
minimises flow loss + WAVE_W * sound loss + MC_W * "adds up" loss (model.gen_losses). Every epoch: the fixed
validation mixtures are generated (N_STEPS Euler steps), decoded and scored at 16 kHz against both voices:
SI-SDR, SI-SDRi, STOI, correct voice (closer to its own talker than to the other), and SI-SDR after the fixed
two-voice mask. gen_best.pt = best validation SI-SDR; gen_last.pt also keeps the optimiser.

Cleaner: generator outputs for CL_N_TRAIN training crops (spoiled memories, as at test time) and CL_N_VAL validation
crops (clean memories) are cached once (float16); the cleaner is trained with -SI-SDR on both voices (lanes in random
order, sometimes a little of the other voice leaked into an output). cleaner_best.pt = best validation SI-SDR.

Every epoch prints one line starting with "EPOCH" / "CLEANER EPOCH" (results/gen_switch_tse/ndf/train.log).
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from data import Audio, Crops, load_ecapa, load_latents
from model import (Cleaner, FrozenDAC, LatentNorm, MultiResMel, build_generator, gen_losses, init_from_switch_tse,
                   load_generator, postfilter2, sample, si_sdr)

CL_N_TRAIN, CL_N_VAL = 1600, 192


def to_dev(b, device):
    out = {k: v.to(device, non_blocking=True) for k, v in b.items()}
    out["bank"] = out["bank"].float()
    return out


@torch.no_grad()
def encode(dac, norm, wav, chunk=12):
    return torch.cat([norm(dac.encode(wav[i:i + chunk])) for i in range(0, len(wav), chunk)])


@torch.no_grad()
def generate(gen, dac, norm, b, steps, g):
    """-> decoded voices (B, 2, N) for a batch from Crops."""
    z_mix = encode(dac, norm, b["mix"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = sample(gen, z_mix, b["c"], b["has_c"], b["bank"], b["blen"], steps, g)
    B, _, T, D = x.shape
    return dac.decode(norm.inverse(x.reshape(2 * B, T, D)), C.WIN_N).view(B, 2, C.WIN_N)


@torch.no_grad()
def validate_gen(gen, dac, norm, loader, device):
    from pystoi import stoi
    gen.eval()
    g = torch.Generator(device=device).manual_seed(C.SEED)
    sis, oth, mixs, pfs, stois = [], [], [], [], []
    for b in loader:
        b = to_dev(b, device)
        y = generate(gen, dac, norm, b, C.N_STEPS, g)
        tgt, mix = b["tgt"], b["mix"]
        sis.append(si_sdr(y, tgt).cpu()); oth.append(si_sdr(y, tgt.flip(1)).cpu())
        mixs.append(si_sdr(mix[:, None].expand_as(tgt), tgt).cpu())
        ya, yb = postfilter2(mix, y[:, 0], y[:, 1], 1.0)
        pfs.append(si_sdr(torch.stack([ya, yb], 1), tgt).cpu())
        yn, tn = y.float().cpu().numpy(), tgt.float().cpu().numpy()
        stois += [stoi(tn[i, k], yn[i, k], C.SR) for i in range(len(yn)) for k in range(2)]
    gen.train()
    sis, oth, mixs, pfs = (torch.cat(v) for v in (sis, oth, mixs, pfs))
    return dict(si_sdr=float(sis.mean()), si_sdri=float((sis - mixs).mean()), acc=float((sis > oth).float().mean()),
                stoi=float(np.mean(stois)), pf_si_sdr=float(pfs.mean()))


def fmt_gen(rec, total, best_mark):
    s = f"EPOCH {rec['epoch']}/{total}"
    if "flow" in rec:
        s += f" | loss flow {rec['flow']:.4f} sound {rec['wave']:.4f} adds-up {rec['mc']:.4f}"
    else:
        s += " | warm start (switch_tse weights, new layers off)"
    s += (f" | val SI-SDR {rec['si_sdr']:+.2f} dB (SI-SDRi {rec['si_sdri']:+.2f}, with fixed mask "
          f"{rec['pf_si_sdr']:+.2f}) STOI {rec['stoi']:.3f} correct {100 * rec['acc']:.1f}%")
    if "sec" in rec:
        s += f" | {rec['sec']:.0f} s"
    return s + (" | best" if best_mark else "")


def train_gen(args):
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = C.DEVICE
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    pre = "smoke_" if args.smoke else ""
    last, best_path, hist_path = (C.CKPT_DIR / f"{pre}gen_{n}" for n in ("last.pt", "best.pt", "history.json"))
    bs = args.batch or C.BATCH_SIZE
    steps = 3 if args.smoke else C.STEPS_PER_EPOCH
    total = 1 if args.smoke else C.EPOCHS

    audio, ecapa = Audio(("train", "val")), load_ecapa()
    lat = load_latents(audio.split("train") + audio.split("val"))
    nw = 0 if args.smoke else 4
    train_dl = DataLoader(Crops(audio, audio.split("train"), ecapa, lat, steps * bs), bs, num_workers=nw,
                          drop_last=True, persistent_workers=nw > 0)
    val_dl = DataLoader(Crops(audio, audio.split("val"), ecapa, lat, 4 if args.smoke else C.N_VAL_CROPS, train=False),
                        bs, num_workers=0)

    dac, norm, mel = FrozenDAC(device), LatentNorm().to(device), MultiResMel().to(device)
    gen = build_generator(args.tiny)
    new = {n for n, _ in gen.named_parameters()} if args.tiny else init_from_switch_tse(gen)
    gen = gen.to(device)
    n_par = sum(p.numel() for p in gen.parameters()) / 1e6
    n_new = sum(p.numel() for n, p in gen.named_parameters() if n in new) / 1e6
    print(f"generator: {n_par:.1f} M parameters ({n_new:.1f} M new); DAC delay {dac.delay}; batch {bs}", flush=True)
    groups = [dict(params=[p for n, p in gen.named_parameters() if n not in new], lr=C.LR),
              dict(params=[p for n, p in gen.named_parameters() if n in new], lr=C.LR_NEW)]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / C.WARMUP_STEPS))

    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        epoch, best, bad, history = ck["epoch"], ck["best"], ck["bad"], ck["history"]
        print(f"resumed from {last.name}: epoch {epoch}, best val SI-SDR {best:+.2f} dB", flush=True)
    else:
        rec = dict(epoch=0, **validate_gen(gen, dac, norm, val_dl, device))
        epoch, best, bad, history = 0, rec["si_sdr"], 0, [rec]
        torch.save(dict(model=gen.state_dict(), epoch=0, best=best), best_path)
        print(fmt_gen(rec, total, True), flush=True)

    while epoch < total and bad < C.PATIENCE:
        t0, fl, wl, ml = time.time(), [], [], []
        for b in train_dl:
            b = to_dev(b, device)
            B = b["mix"].shape[0]
            z = encode(dac, norm, torch.cat([b["mix"], b["tgt"][:, 0], b["tgt"][:, 1]]))
            z_mix, z_tgt = z[:B], torch.stack([z[B:2 * B], z[2 * B:]], 1)
            flow, wav, mc = gen_losses(gen, dac, norm, mel, b, z_mix, z_tgt)
            loss = flow + C.WAVE_W * wav + C.MC_W * mc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), C.GRAD_CLIP)
            opt.step(); sched.step()
            fl.append(flow.item()); wl.append(wav.item()); ml.append(mc.item())
        epoch += 1
        rec = dict(epoch=epoch, flow=float(np.mean(fl)), wave=float(np.mean(wl)), mc=float(np.mean(ml)))
        rec.update(validate_gen(gen, dac, norm, val_dl, device))
        rec["sec"] = time.time() - t0
        rec["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0
        improved = rec["si_sdr"] > best
        if improved:
            best, bad = rec["si_sdr"], 0
            torch.save(dict(model=gen.state_dict(), epoch=epoch, best=best), best_path)
        else:
            bad += 1
        history.append(rec)
        print(fmt_gen(rec, total, improved) + f" | gpu {rec['max_mem_gb']:.1f} GB", flush=True)
        torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                        best=best, bad=bad, history=history), last)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=1)
    print(f"GENERATOR DONE: epoch {epoch}, best val SI-SDR {best:+.2f} dB -> {best_path}", flush=True)


# ================================================================ cleaner
@torch.no_grad()
def build_cleaner_cache(args, device):
    pre = "smoke_" if args.smoke else ""
    paths = {s: C.CACHE_DIR / f"{pre}cleaner_{s}.npz" for s in ("train", "val")}
    if all(p.exists() for p in paths.values()):
        return paths
    gen = (build_generator(True).to(device).eval() if args.tiny else
           load_generator(C.CKPT_DIR / f"{pre}gen_best.pt", device))
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    audio, ecapa = Audio(("train", "val")), load_ecapa()
    lat = load_latents(audio.split("train") + audio.split("val"))
    n_tr, n_va = (8, 8) if args.smoke else (CL_N_TRAIN, CL_N_VAL)
    for split, n, train in (("train", n_tr, True), ("val", n_va, False)):
        if paths[split].exists():
            continue
        ds = Crops(audio, audio.split(split), ecapa, lat, n, train=train, seed=C.SEED + 7, p_drop=0.0)
        dl = DataLoader(ds, C.BATCH_SIZE, num_workers=0 if args.smoke else 2)
        g = torch.Generator(device=device).manual_seed(C.SEED + 7)
        arrs = {k: np.zeros((n, 2, C.WIN_N) if k != "mix" else (n, C.WIN_N), np.float16) for k in ("mix", "tgt", "gen")}
        i = 0
        for b in dl:
            b = to_dev(b, device)
            y = generate(gen, dac, norm, b, C.N_STEPS, g)
            k = len(y)
            arrs["mix"][i:i + k] = b["mix"].cpu().numpy()
            arrs["tgt"][i:i + k] = b["tgt"].cpu().numpy()
            arrs["gen"][i:i + k] = y.cpu().numpy()
            i += k
            if (i // k) % 20 == 0:
                print(f"  cleaner cache {split}: {i}/{n}", flush=True)
        np.savez(paths[split], **arrs)
        print(f"  -> {paths[split]} ({sum(a.nbytes for a in arrs.values()) / 1e6:.0f} MB)", flush=True)
    del gen
    torch.cuda.empty_cache()
    return paths


def train_cleaner(args):
    torch.manual_seed(C.SEED)
    device = C.DEVICE
    pre = "smoke_" if args.smoke else ""
    paths = build_cleaner_cache(args, device)
    tr, va = (dict(np.load(paths[s])) for s in ("train", "val"))
    best_path, last, hist_path = (C.CKPT_DIR / f"{pre}cleaner_{n}" for n in ("best.pt", "last.pt", "history.json"))
    net = Cleaner().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=C.CL_LR, weight_decay=C.CL_WD)
    rng = np.random.default_rng(C.SEED)
    vt = {k: torch.from_numpy(v.astype(np.float32)) for k, v in va.items()}
    bs, vbs = (2, 2) if args.smoke else (C.CL_BATCH, 16)              # the T-F activations are large

    @torch.no_grad()
    def val():
        net.eval()
        out = dict(cleaner=[], fixed=[], generator=[])
        for i in range(0, len(vt["mix"]), vbs):
            mix, tgt, y = (vt[k][i:i + vbs].to(device) for k in ("mix", "tgt", "gen"))
            out["cleaner"].append(si_sdr(torch.stack(net(mix, y[:, 0], y[:, 1]), 1), tgt).cpu())
            out["fixed"].append(si_sdr(torch.stack(postfilter2(mix, y[:, 0], y[:, 1], 1.0), 1), tgt).cpu())
            out["generator"].append(si_sdr(y, tgt).cpu())
        net.train()
        return {k: float(torch.cat(v).clamp(max=C.SI_SDR_CAP).mean()) for k, v in out.items()}

    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        epoch, best, bad, history = ck["epoch"], ck["best"], ck["bad"], ck["history"]
        print(f"resumed cleaner: epoch {epoch}, best val {best:+.2f} dB", flush=True)
    else:
        r = val()
        epoch, best, bad, history = 0, r["cleaner"], 0, [dict(epoch=0, **r)]
        torch.save(dict(model=net.state_dict(), epoch=0, best=best), best_path)
        print(f"CLEANER EPOCH 0/{C.CL_EPOCHS} | start = fixed mask | val cleaner {r['cleaner']:+.2f} dB (fixed mask "
              f"{r['fixed']:+.2f}, generator {r['generator']:+.2f})", flush=True)
    total, steps = (1, 3) if args.smoke else (C.CL_EPOCHS, C.CL_STEPS)
    n = len(tr["mix"])
    while epoch < total and bad < C.CL_PATIENCE:
        t0, losses = time.time(), []
        for _ in range(steps):
            idx = rng.choice(n, bs, replace=False)
            mix, tgt, y = (torch.from_numpy(tr[k][idx].astype(np.float32)).to(device) for k in ("mix", "tgt", "gen"))
            if rng.random() < 0.5:                                # lanes in random order
                tgt, y = tgt.flip(1), y.flip(1)
            leak = torch.from_numpy((rng.random((len(idx), 2)) < C.CL_DEGRADE_P) *
                                    rng.uniform(0, C.CL_DEGRADE_MAX, (len(idx), 2))).float().to(device)
            y = y + leak[..., None] * y.flip(1)
            g = torch.from_numpy(10 ** (rng.uniform(-6, 6, len(idx)) / 20)).float().to(device)[:, None]
            out = torch.stack(net(mix * g, y[:, 0] * g, y[:, 1] * g), 1)
            loss = -si_sdr(out, tgt * g[:, None]).clamp(max=C.SI_SDR_CAP).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(-loss.item())
        epoch += 1
        r = val()
        improved = r["cleaner"] > best
        if improved:
            best, bad = r["cleaner"], 0
            torch.save(dict(model=net.state_dict(), epoch=epoch, best=best), best_path)
        else:
            bad += 1
        history.append(dict(epoch=epoch, train=float(np.mean(losses)), sec=time.time() - t0, **r))
        print(f"CLEANER EPOCH {epoch}/{total} | train {np.mean(losses):+.2f} dB | val cleaner {r['cleaner']:+.2f} dB "
              f"(fixed mask {r['fixed']:+.2f}, generator {r['generator']:+.2f}) | {time.time() - t0:.0f} s"
              + (" | best" if improved else ""), flush=True)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best, bad=bad,
                        history=history), last)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=1)
    print(f"CLEANER DONE: epoch {epoch}, best val SI-SDR {best:+.2f} dB -> {best_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "cleaner", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="smoke only: small random generator, no warm start")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--batch", type=int, default=None)
    args = ap.parse_args()
    if args.stage in ("gen", "all"):
        train_gen(args)
    if args.stage in ("cleaner", "all"):
        train_cleaner(args)


if __name__ == "__main__":
    main()
