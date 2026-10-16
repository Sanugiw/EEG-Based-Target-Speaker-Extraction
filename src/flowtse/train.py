"""Train FlowTSE on 2 s windows, and (separately) the phase-conditioned vocoder.

    python train.py                       # resumes from checkpoints/flowtse/last.pt if present
    python train.py --fresh               # ignore last.pt
    python train.py --size paper          # the paper's 22 x 1024 DiT (~336 M parameters)
    python train.py --epochs 2 --steps_per_epoch 5 --val_windows 8 --ckpt_dir /tmp/x    # smoke test
    python train.py --vocoder             # phase vocoder, 5000 steps [paper] -> checkpoints/flowtse/phase_vocoder/
    python train.py --vocoder --steps 20 --val_every 10 --ckpt_dir /tmp/pv              # smoke test

FlowTSE: conditional flow matching on (target mel | mixture mel, enrollment mel).
The training windows are the 2 s windows of every listen of the training stimuli (data.TrainWindows:
from the first attention marker, every TRAIN_STRIDE_S, purity >= TRAIN_MIN_PURITY); the mixture is
left + right and the target the talker the subject attended, named by a 1-5 s clean enrollment of
that talker. An epoch is one shuffled pass over them, BATCH_SIZE x GRAD_ACCUM windows per optimizer
step. Every VAL_EVERY epochs the EMA model is sampled with the full ODE sampler (NFE steps, CFG) on
fixed validation windows (true attention labels), vocoded with the pretrained Vocos and scored:
val/mag_si_sdr selects best.pt.

Phase-conditioned vocoder (paper Sec. 3.3), independent of FlowTSE:
Input: the CLEAN target mel and the complex STFT of the mixture; output: the target waveform;
loss: -SI-SDR [paper]. The same training windows as FlowTSE, reshuffled every pass. Initialised from
the pretrained Vocos, so step 0 equals plain Vocos.
Validation: SI-SDR on fixed val windows from the clean mel (an upper bound for FlowTSE's mel), next
to the pretrained Vocos on the same mels.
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
from data import Store, TrainWindows, batch_waves, eval_windows
from metrics import to_metric_sr, window_metrics
from model import FlowTSE, PhaseVocoder, extract, level_gain, load_vocos, log_mel, n_params, prepare, vocos_decode


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--vocoder", action="store_true", help="train the phase-conditioned vocoder instead of FlowTSE")
    p.add_argument("--batch", type=int, default=None, help=f"default {C.BATCH_SIZE} / vocoder {C.PV_BATCH}")
    p.add_argument("--lr", type=float, default=None, help=f"default {C.LR} / vocoder {C.PV_LR}")
    p.add_argument("--val_every", type=int, default=None,
                   help=f"epochs (default {C.VAL_EVERY}) / vocoder: steps (default {C.PV_VAL_EVERY})")
    p.add_argument("--val_windows", type=int, default=C.VAL_WINDOWS)
    p.add_argument("--ckpt_dir", type=Path, default=None, help="default checkpoints/flowtse[/phase_vocoder]")
    p.add_argument("--workers", type=int, default=C.NUM_WORKERS)
    f = p.add_argument_group("FlowTSE only")
    f.add_argument("--size", default=C.MODEL_SIZE, choices=list(C.MODEL_SIZES))
    f.add_argument("--epochs", type=int, default=C.EPOCHS)
    f.add_argument("--steps_per_epoch", type=int, default=None, help="cap per epoch (smoke tests); default: full pass")
    f.add_argument("--accum", type=int, default=C.GRAD_ACCUM)
    f.add_argument("--val_nfe", type=int, default=C.NFE, help="ODE steps at validation")
    f.add_argument("--resume", type=Path, default=None, help="checkpoint (default: <ckpt_dir>/last.pt)")
    f.add_argument("--fresh", action="store_true")
    v = p.add_argument_group("vocoder only")
    v.add_argument("--steps", type=int, default=C.PV_STEPS)
    a = p.parse_args()
    defaults = dict(batch=(C.BATCH_SIZE, C.PV_BATCH), lr=(C.LR, C.PV_LR), val_every=(C.VAL_EVERY, C.PV_VAL_EVERY),
                    ckpt_dir=(C.CKPT_DIR, C.VOCODER_DIR))
    for k, d in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, d[a.vocoder])
    return a


# ==================================================================================================
# FLOWTSE
# ==================================================================================================

def to_mels(tgt, itf, enr, enr_len, device):
    """Waveform batch -> (enr_mel, enr_frames, mix_mel, tgt_mel), every window at TARGET_RMS."""
    tgt, itf = tgt.to(device, non_blocking=True), itf.to(device, non_blocking=True)
    mix_n, g, mix_mel, enr_mel, enr_frames = prepare(tgt + itf, enr, enr_len, device)
    return enr_mel, enr_frames, mix_mel, log_mel(tgt * g[:, None])


def val_set(store, n):
    wins = eval_windows(store, "val", C.WIN, seed=C.SEED)
    wins = [w for w in wins if store.wave(w["stim"], w["side"], w["start"], C.WIN).std() > C.MIN_REF_RMS]
    return [wins[i] for i in np.linspace(0, len(wins) - 1, min(n, len(wins))).astype(int)]


@torch.no_grad()
def validate(model, vocos, store, wins, nfe, device):
    tgt, itf, enr, lens = batch_waves(store, wins, C.WIN)
    g = torch.random.get_rng_state()
    gc = torch.cuda.get_rng_state() if device == "cuda" else None
    torch.manual_seed(0)
    if gc is not None:
        torch.cuda.manual_seed(0)
    enr_mel, enr_frames, mix_mel, tgt_mel = to_mels(tgt, itf, enr, lens, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=C.AMP):
        vloss = float(model.loss(enr_mel, enr_frames, mix_mel, tgt_mel))   # fixed noise: comparable across epochs
    est, mel = extract(model, tgt + itf, enr, lens, vocos, "vocos", nfe=nfe, return_mel=True)
    torch.random.set_rng_state(g)
    if gc is not None:
        torch.cuda.set_rng_state(gc)
    mel_l1 = float((mel.to(device) - tgt_mel).abs().mean())
    E, T, I = to_metric_sr(est), to_metric_sr(tgt), to_metric_sr(itf)
    ms = [window_metrics(e, t, i, with_quality=False) for e, t, i in zip(E, T, I)]
    side = np.array([w["side"] for w in wins])
    acc = np.array([m["correct"] for m in ms], float)
    return {"val/loss": vloss, "val/mel_l1": mel_l1,
            "val/mag_si_sdr": float(np.mean([m["mag_si_sdr"] for m in ms])),
            "val/mag_si_sdr_i": float(np.mean([m["mag_si_sdr_i"] for m in ms])),
            "val/acc": float(acc.mean()),
            "val/acc_left": float(acc[side == 0].mean()) if (side == 0).any() else float("nan"),
            "val/acc_right": float(acc[side == 1].mean()) if (side == 1).any() else float("nan")}


def save(path, model, ema, opt, epoch, step, history, best, args, with_opt=True):
    """best.pt / epoch snapshots keep only the weights (disk); last.pt also keeps the optimizer."""
    d = dict(ema=ema.state_dict(), epoch=epoch, step=step, history=history, best=best,
             model_kw=dict(size=args.size),
             config={k: getattr(C, k) for k in dir(C) if k.isupper()
                     and isinstance(getattr(C, k), (int, float, str, tuple, list))},
             args={k: str(v) for k, v in vars(args).items()})
    if with_opt:
        d.update(model=model.state_dict(), opt=opt.state_dict())
    torch.save(d, path)


def train_flowtse(args):
    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.SEED), np.random.seed(C.SEED)

    store = Store()
    resume = args.resume or args.ckpt_dir / "last.pt"
    ck = torch.load(resume, map_location="cpu", weights_only=False) if not args.fresh and resume.exists() else None
    if ck is not None:
        args.size = ck["model_kw"]["size"]
    model = FlowTSE(size=args.size).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=C.WEIGHT_DECAY)
    vocos = load_vocos(device)
    train_set = TrainWindows(store)
    print(f"FlowTSE ({args.size}) DiT: {n_params(model) / 1e6:.1f} M parameters; {len(train_set)} training windows "
          f"from {len(store.listens('train'))} listens of {len({x['stim'] for x in store.listens('train')})} stimuli")

    epoch0, step, history, best = 0, 0, [], -1e9
    if ck is not None:
        model.load_state_dict(ck["model"]), ema.load_state_dict(ck["ema"]), opt.load_state_dict(ck["opt"])
        epoch0, step, history, best = ck["epoch"], ck["step"], ck["history"], ck["best"]
        print(f"resumed {resume} at epoch {epoch0}, step {step}, best {best:.2f}")
        del ck
    torch.manual_seed(C.SEED + step)

    vwins = val_set(store, args.val_windows)
    loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    n_steps = len(loader) // args.accum
    if args.steps_per_epoch:
        n_steps = min(n_steps, args.steps_per_epoch)

    for epoch in range(epoch0 + 1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        it = iter(loader)
        bar = tqdm(range(n_steps), desc=f"epoch {epoch}/{args.epochs}", unit="step",
                   dynamic_ncols=True, mininterval=2)
        for _ in bar:
            lr = args.lr * min(1.0, (step + 1) / C.WARMUP_STEPS)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for _ in range(args.accum):
                mels = to_mels(*next(it), device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=C.AMP):
                    loss = model.loss(*mels) / args.accum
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

        rec = {"epoch": epoch, "step": step, "train/loss": float(np.mean(losses)), "time_s": time.time() - t0}
        if epoch % args.val_every == 0 or epoch == args.epochs:
            rec.update(validate(ema, vocos, store, vwins, args.val_nfe, device))
        history.append(rec)
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()),
              flush=True)

        if rec.get(C.MONITOR, -1e9) > best:
            best = rec[C.MONITOR]
            save(args.ckpt_dir / "best.pt", model, ema, opt, epoch, step, history, best, args, with_opt=False)
            print(f"  new best {C.MONITOR} = {best:.2f} dB -> best.pt")
        save(args.ckpt_dir / "last.pt", model, ema, opt, epoch, step, history, best, args)
        if C.KEEP_EPOCH_CKPTS:
            save(args.ckpt_dir / f"epoch{epoch:03d}.pt", model, ema, opt, epoch, step, history, best, args,
                 with_opt=False)
            for f in sorted(args.ckpt_dir.glob("epoch*.pt"))[:-C.KEEP_EPOCH_CKPTS]:
                f.unlink()
        (args.ckpt_dir / "history.json").write_text(json.dumps(history, indent=1))
        keys = sorted({k for r in history for k in r})
        with open(args.ckpt_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader(), w.writerows(history)


# ==================================================================================================
# PHASE-CONDITIONED VOCODER
# ==================================================================================================

def neg_si_sdr(est, ref, eps=1e-8):
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    a = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps)
    s = a * ref
    return -10 * torch.log10(s.pow(2).sum(-1) / ((est - s).pow(2).sum(-1) + eps) + eps)


def vocoder_batch(tgt, itf, device):
    tgt, itf = tgt.to(device), itf.to(device)
    g = level_gain(tgt + itf)[:, None]
    tgt, mix = tgt * g, (tgt + itf) * g
    return log_mel(tgt), mix, tgt


@torch.no_grad()
def validate_vocoder(fn, store, wins, device):
    tgt, itf, _, _ = batch_waves(store, wins, C.WIN)
    mel, mix, _ = vocoder_batch(tgt, itf, device)
    est = torch.cat([fn(mel[i:i + 16], mix[i:i + 16]) for i in range(0, len(mel), 16)]).cpu()
    ms = [window_metrics(e, t, i, with_quality=False)
          for e, t, i in zip(to_metric_sr(est), to_metric_sr(tgt), to_metric_sr(itf))]
    return {k: float(np.mean([m[k] for m in ms])) for k in ("si_sdr", "si_sdr_i", "mag_si_sdr", "correct_wav")}


def train_vocoder(a):
    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    a.ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.SEED)
    store = Store()
    vocos = load_vocos(device)
    pv = PhaseVocoder().to(device)
    pv.train()
    opt = torch.optim.AdamW(pv.parameters(), lr=a.lr, weight_decay=C.WEIGHT_DECAY)
    vwins = val_set(store, a.val_windows)
    loader = DataLoader(TrainWindows(store, seed=C.SEED + 1), batch_size=a.batch, shuffle=True,
                        num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)

    def endless():                                          # a new shuffled pass when one ends
        while True:
            yield from loader
    it = endless()

    base = validate_vocoder(lambda m, x: vocos_decode(vocos, m, x.shape[-1]), store, vwins, device)
    print(f"pretrained Vocos on clean val mels: SI-SDR {base['si_sdr']:.2f} dB, mag SI-SDR {base['mag_si_sdr']:.2f} dB")
    history, best = [dict(step=0, **{f"vocos/{k}": v for k, v in base.items()})], -1e9
    bar = tqdm(range(1, a.steps + 1), desc="phase vocoder", dynamic_ncols=True, mininterval=2)
    losses = []
    for step in bar:
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / C.PV_WARMUP)
        tgt, itf, _, _ = next(it)
        mel, mix, ref = vocoder_batch(tgt, itf, device)
        loss = neg_si_sdr(pv(mel, mix), ref).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pv.parameters(), C.GRAD_CLIP)
        opt.step()
        losses.append(float(loss))
        bar.set_postfix(si_sdr=f"{-np.mean(losses[-20:]):.2f}")
        if step % a.val_every == 0 or step == a.steps:
            pv.eval()
            v = validate_vocoder(pv, store, vwins, device)
            pv.train()
            rec = dict(step=step, train_si_sdr=-float(np.mean(losses[-a.val_every:])), **{f"val/{k}": x for k, x in v.items()})
            history.append(rec)
            bar.write(" | ".join(f"{k} {x:.4g}" if isinstance(x, float) else f"{k} {x}" for k, x in rec.items()))
            ck = dict(model=pv.state_dict(), step=step, history=history, model_kw={})
            if v["si_sdr"] > best:
                best = v["si_sdr"]
                torch.save(ck, a.ckpt_dir / "best.pt")
                bar.write(f"  new best val SI-SDR {best:.2f} dB -> {a.ckpt_dir / 'best.pt'}")
            (a.ckpt_dir / "history.json").write_text(json.dumps(history, indent=1))
    print(f"done; best val SI-SDR (clean mel) {best:.2f} dB vs pretrained Vocos {base['si_sdr']:.2f} dB")


def main():
    a = parse()
    train_vocoder(a) if a.vocoder else train_flowtse(a)


if __name__ == "__main__":
    main()
