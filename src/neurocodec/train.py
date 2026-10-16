"""Multi-phase training of the switch-aware NeuroCodec, with resumable checkpoints.

    python train.py                      # start (or auto-resume from last.pt)
    python train.py --fresh              # ignore existing checkpoints
    python train.py --resume <path.pt>   # resume from a specific checkpoint
    python train.py --epochs 3 --steps 10 --val-steps 2     # quick smoke run

The EEG encoder starts from pretrain_eeg.py's weights (config.EEG_PRETRAINED) when they exist and
is fine-tuned at EEG_LR_SCALE x the learning rate; otherwise it is trained from scratch at full LR.

Phases (config.PHASES), following the poster's schedule:
    1 latent         L1 on the DAC latent of the attended talker (+ attended-ear CE)
    2 mel_rampup     multi-resolution mel L1 and -SI-SDR ramped in
    3 mel_hold       full mel + SI-SDR weight
    4 disc_pretrain  NeuroCodec frozen; the MPD + multi-band STFT discriminator is trained alone
    5 adv_rampup     adversarial + feature-matching losses ramped in, both networks trained
    6 adv_converge   full adversarial weight until the validation metric stops improving

Checkpoints, in config.CKPT_DIR (all hold model + discriminator + both optimisers + scheduler):
    last.pt      every CKPT_EVERY_STEPS and at every epoch end -> resumable
    best.pt      best validation MONITOR so far (what evaluate.py / infer.py load)
    phase_<n>_<name>_best.pt    best within each phase
    epoch###.pt  rolling snapshots (KEEP_EPOCH_CKPTS kept)
    history.json / history.csv  per-epoch metrics

After every epoch the whole validation trials in config.PROGRESS_TRIALS are reconstructed into
results/neurocodec/progress/ (one wav + figure per epoch, and progress.csv).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import config as C
import data as ND
from codec import (AudioDiscriminator, FrozenDAC, MultiResMel, disc_loss, gen_adv_loss,
                   random_crops, si_sdr, sisdr_loss, state_loss, stoi_batch)
from model import build_model, load_weights

LOSSES = ("latent", "mel", "sisdr", "state", "adv", "fm")
MAXIMA = {"latent": 1.0, "mel": C.W_MEL_MAX, "sisdr": C.W_SISDR_MAX, "state": 1.0,
          "adv": C.W_ADV_MAX, "fm": C.W_FM_MAX}


# ------------------------------------------------------------------ phases
def phase_plan(phases=None):
    """-> one dict per epoch: phase index/name, what is trained, and the loss weights."""
    plan = []
    for pi, ph in enumerate(phases or C.PHASES):
        for e in range(ph["epochs"]):
            w = {}
            for k in LOSSES:
                v = ph.get(k, 0.0)
                w[k] = MAXIMA[k] * ((e + 1) / ph["epochs"] if v == "ramp" else float(v))
            plan.append({"phase": pi, "name": ph["name"], "train": ph["train"], "w": w})
    return plan


# ------------------------------------------------------------------ checkpoints
def save_ckpt(path, nets, step, epoch, best, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": nets["model"].state_dict(), "disc": nets["disc"].state_dict(),
                "opt": nets["opt"].state_dict(), "opt_d": nets["opt_d"].state_dict(),
                "sched": nets["sched"].state_dict(), "step": step, "epoch": epoch, "best": best,
                "history": history, "config": cfg_snapshot()}, tmp)
    tmp.replace(path)


def load_ckpt(path, nets, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    nets["model"].load_state_dict(ck["model"])
    for k in ("disc", "opt", "opt_d", "sched"):
        if ck.get(k):
            nets[k].load_state_dict(ck[k])
    return ck


def cfg_snapshot():
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(C).items()
            if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple, dict, Path))}


def prune_epoch_ckpts(d, keep):
    for p in sorted(d.glob("epoch*.pt"))[:-keep] if keep > 0 else []:
        p.unlink(missing_ok=True)


def resume_path(args):
    if args.fresh or args.resume == "none":
        return None
    p = C.CKPT_DIR / "last.pt" if args.resume == "auto" else Path(args.resume)
    return p if p.exists() else None


# ------------------------------------------------------------------ one batch
def forward_batch(batch, model, codec, mel_fn, w, device, need_audio=False):
    """NeuroCodec forward + its non-adversarial losses. -> dict (est = decoded waveform or None)."""
    eeg = batch["eeg"].to(device, non_blocking=True)
    mix = batch["mix"].to(device, non_blocking=True)
    ref = batch["ref"].to(device, non_blocking=True)
    state = batch["state"].to(device, non_blocking=True)
    subj = batch["subj"].to(device, non_blocking=True) if C.SUBJECT_FILM else None
    ok = batch["ref_rms"].to(device) >= C.MIN_REF_RMS

    with torch.no_grad():
        z_mix, z_tgt = codec.encode(mix), codec.encode(ref)
    out = model(z_mix, eeg, subj)
    zero = torch.zeros((), device=device)
    l = {"latent": F.l1_loss(out["z"], z_tgt), "mel": zero, "sisdr": zero, "adv": zero, "fm": zero}
    l["state"], acc = state_loss(out["state_logits"], state)

    est = None
    if need_audio or w["mel"] > 0 or w["sisdr"] > 0:
        est, _ = codec.decode(out["z"], length=ref.shape[-1])
        if w["mel"] > 0:
            l["mel"] = mel_fn(est, ref)
        if w["sisdr"] > 0:
            l["sisdr"] = sisdr_loss(est, ref, ok)
    return {"l": l, "acc": acc, "est": est, "mix": mix, "ref": ref, "ok": ok}


def total_loss(l, w):
    return sum(w[k] * l[k] for k in LOSSES)


# ------------------------------------------------------------------ validation
@torch.no_grad()
def validate(loader, model, codec, mel_fn, w, device, amp=True, stoi_batches=4):
    """Validation metrics, split into windows with and without an attention switch."""
    model.eval()
    acc = {}
    wv = {**w, "mel": max(w["mel"], 1e-9), "sisdr": max(w["sisdr"], 1e-9)}
    for bi, batch in enumerate(loader):
        with torch.autocast("cuda", torch.bfloat16, enabled=amp and device == "cuda"):
            r = forward_batch(batch, model, codec, mel_fn, wv, device, need_audio=True)
        est = r["est"].float()
        ok = r["ok"].cpu().numpy()
        has_sw = batch["has_switch"].numpy().astype(bool)
        sdr = si_sdr(est, r["ref"]).cpu().numpy()
        sdr_mix = si_sdr(r["mix"], r["ref"]).cpu().numpy()
        sdr_other = si_sdr(est, batch["other"].to(device)).cpu().numpy()
        acc.setdefault("loss", []).append(float(total_loss(r["l"], w)))
        for k in ("latent", "mel", "sisdr", "state"):
            acc.setdefault(k, []).append(float(r["l"][k]))
        acc.setdefault("state_acc", []).append(float(r["acc"]))
        for name, m in (("", ok), ("_switch", ok & has_sw), ("_stable", ok & ~has_sw)):
            acc.setdefault(f"si_sdr_i{name}", []).extend((sdr - sdr_mix)[m].tolist())
        acc.setdefault("si_sdr", []).extend(sdr[ok].tolist())
        acc.setdefault("picks_att", []).extend((sdr > sdr_other)[ok].astype(float).tolist())
        acc.setdefault("att_margin", []).extend((sdr - sdr_other)[ok].tolist())
        if bi < stoi_batches and ok.any():                  # pystoi is CPU-bound: a subset only
            acc.setdefault("stoi", []).append(stoi_batch(est[r["ok"]], r["ref"][r["ok"]]))
    model.train()
    return {f"val/{k}": float(np.nanmean(v)) if len(v) else float("nan") for k, v in acc.items()}


# ------------------------------------------------------------------ output progress
class _Ext:
    """infer.Extractor interface over the in-training model and codec."""

    def __init__(self, model, codec, device):
        self.model, self.codec, self.dev = model, codec, device

    @torch.no_grad()
    def __call__(self, mix, eeg, subj):
        mix, eeg = torch.as_tensor(mix, device=self.dev), torch.as_tensor(eeg, device=self.dev)
        s = torch.full((len(mix),), subj, device=self.dev) if C.SUBJECT_FILM else None
        with torch.autocast("cuda", torch.bfloat16, enabled=self.dev == "cuda"):
            out = self.model(self.codec.encode(mix), eeg, s)
            wav, _ = self.codec.decode(out["z"], length=mix.shape[-1])
        p = torch.softmax(out["state_logits"].float(), -1)[..., 1]
        return wav.float().cpu().numpy(), p.cpu().numpy()


def progress_records():
    val = ND.split_records(ND.load_index(), "val")
    recs = []
    for subj, k in C.PROGRESS_TRIALS:
        mine = [r for r in val if r["subject"] == subj]
        if len(mine) > k:
            recs.append(mine[k])
    return recs


def write_progress(recs, model, codec, device, epoch, name):
    """Reconstruct the progress trials with the current weights -> wav + figure + one csv row each."""
    from infer import reconstruct, save_trial, trial_metrics
    model.eval()
    d = C.OUT_DIR / "progress"
    ext = _Ext(model, codec, device)
    lines = []
    for rec in recs:
        out, mix, ref, other, post, win = reconstruct(ext, rec, batch=8)
        rows, m = trial_metrics(rec, out, mix, ref, other, win)
        tag = f"{rec['subject']}_trial{rec['trial']:03d}"
        save_trial(rec, out, mix, ref, post, rows, d, f"{tag}_e{epoch:03d}",
                   title=f"{tag} after epoch {epoch} [{name}]", extras=epoch == 0)
        sdr_i = np.mean([x[2] - x[3] for x in rows]) if rows else float("nan")
        row = {"epoch": epoch, "phase": name, "trial": tag, "si_sdr_i": round(float(sdr_i), 2),
               "picks_attended": m.get("picks_attended"), "stoi": m["stoi"]}
        new = not (d / "progress.csv").exists()
        with (d / "progress.csv").open("a", newline="") as f:
            cw = csv.DictWriter(f, list(row))
            if new:
                cw.writeheader()
            cw.writerow(row)
        lines.append(f"{tag} SI-SDRi {sdr_i:+.2f} picks-att {m.get('picks_attended', float('nan')):.2f} "
                     f"STOI {m['stoi']:.3f}")
    model.train()
    return " | ".join(lines)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="auto", help="'auto' | path | 'none'")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="cut the schedule to this many epochs")
    ap.add_argument("--steps", type=int, default=None, help="override STEPS_PER_EPOCH")
    ap.add_argument("--val-steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-progress", action="store_true", help="skip the per-epoch reconstructions")
    ap.add_argument("--device", default=C.DEVICE)
    args = ap.parse_args()
    C.STEPS_PER_EPOCH = args.steps or C.STEPS_PER_EPOCH
    C.VAL_STEPS = args.val_steps or C.VAL_STEPS
    C.BATCH_SIZE = args.batch or C.BATCH_SIZE

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, tr_ds, va_ds = ND.make_loaders(C.BATCH_SIZE, args.workers)
    print(f"train {len(tr_ds.recs)} trials / {len(tr_ds.grid)} windows "
          f"({100 * len(tr_ds.switch_idx) / max(len(tr_ds.grid), 1):.0f}% with a switch)  |  "
          f"val {len(va_ds.recs)} trials, {C.VAL_STEPS * C.BATCH_SIZE} windows over all subjects")

    model = build_model().to(device)
    disc = AudioDiscriminator().to(device)
    codec = FrozenDAC(device)
    mel_fn = MultiResMel(device=device)
    print(f"model {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M | discriminator "
          f"{sum(p.numel() for p in disc.parameters()) / 1e6:.2f} M | DAC frozen | {device}")

    plan = phase_plan()[:args.epochs] if args.epochs else phase_plan()
    resume = resume_path(args)
    eeg_scale = 1.0
    if C.EEG_PRETRAINED.exists() and not resume:
        load_weights(model.eeg_enc, C.EEG_PRETRAINED)
        eeg_scale = C.EEG_LR_SCALE
        print(f"EEG encoder initialised from {C.EEG_PRETRAINED.name}, fine-tuned at {eeg_scale} x LR")
    eeg_ids = {id(p) for p in model.eeg_enc.parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) not in eeg_ids], "lr": C.LR},
              {"params": list(model.eeg_enc.parameters()), "lr": C.LR * eeg_scale}]
    opt = torch.optim.AdamW(groups, lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=C.DISC_LR, betas=(0.8, 0.99))
    # one LR cycle over the epochs in which the NeuroCodec is actually updated
    total_steps = max(sum(p["train"] != "disc" for p in plan) * C.STEPS_PER_EPOCH, 4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=total_steps,
        pct_start=min(max(0.05, 2.0 / total_steps), 0.5), div_factor=10, final_div_factor=100)
    nets = {"model": model, "disc": disc, "opt": opt, "opt_d": opt_d, "sched": sched}

    step, start_epoch, best, history = 0, 0, -1e9, []
    if resume:
        ck = load_ckpt(resume, nets, device)
        step, start_epoch = ck.get("step", 0), ck.get("epoch", 0)
        best, history = ck.get("best", -1e9), ck.get("history", [])
        print(f"[resume] {resume} at epoch {start_epoch}, step {step}, best {C.MONITOR}={best:.3f}")
    elif not args.no_progress:
        (C.OUT_DIR / "progress" / "progress.csv").unlink(missing_ok=True)

    # Early stopping applies to the last phase only, with patience restarting at each phase: the
    # earlier phases are fixed-length steps of the schedule and must all run.
    bad_epochs, last_phase = 0, plan[-1]["phase"]
    phase_best = {}
    for r in history:
        phase_best[r["phase"]] = max(phase_best.get(r["phase"], -1e9), r.get(C.MONITOR, -1e9))
    prog = [] if args.no_progress else progress_records()
    amp = C.AMP and device == "cuda"
    crop = int(C.DISC_CROP_S * C.CODEC_SR)
    model.train()

    for epoch in range(start_epoch, len(plan)):
        p = plan[epoch]
        w, train_g, train_d = p["w"], p["train"] != "disc", p["train"] != "gen"
        if epoch > start_epoch and p["phase"] != plan[epoch - 1]["phase"]:
            bad_epochs = 0
        model.train(train_g)
        t0 = time.time()
        run = {}
        for it, batch in enumerate(train_loader):
            with torch.set_grad_enabled(train_g), \
                    torch.autocast("cuda", torch.bfloat16, enabled=amp):
                r = forward_batch(batch, model, codec, mel_fn, w, device, need_audio=train_d)
            l = r["l"]
            if train_d:                                     # discriminator step on detached audio
                fake, real = random_crops(r["est"].float(), r["ref"], crop)
                l_d = disc_loss(disc, fake.detach(), real)
                opt_d.zero_grad(set_to_none=True)
                l_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
                opt_d.step()
                run.setdefault("d_loss", []).append(float(l_d))
                if train_g and (w["adv"] > 0 or w["fm"] > 0):
                    l["adv"], l["fm"] = gen_adv_loss(disc, fake, real)
            if train_g:
                loss = total_loss(l, w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
                opt.step()
                if sched.last_epoch < sched.total_steps - 1:
                    sched.step()
                run.setdefault("loss", []).append(float(loss))
                run.setdefault("grad", []).append(float(gn))
            step += 1
            for k in LOSSES:
                run.setdefault(k, []).append(float(l[k]))
            run.setdefault("state_acc", []).append(float(r["acc"]))
            if it % 100 == 0:
                print(f"  e{epoch:03d} [{p['name']}] {it:4d}/{C.STEPS_PER_EPOCH} " + " ".join(
                    f"{k} {np.mean(v[-100:]):.3f}" for k, v in run.items() if k != "grad"), flush=True)
            if step % C.CKPT_EVERY_STEPS == 0:
                save_ckpt(C.CKPT_DIR / "last.pt", nets, step, epoch, best, history)

        val = validate(val_loader, model, codec, mel_fn, w, device, amp)
        rec = {"epoch": epoch, "phase": p["phase"], "phase_name": p["name"], "step": step,
               "lr": sched.get_last_lr()[0], "secs": round(time.time() - t0, 1),
               **{f"train/{k}": round(float(np.nanmean(v)), 5) for k, v in run.items()},
               **{k: round(v, 4) for k, v in val.items()}}
        prog_line = write_progress(prog, model, codec, device, epoch, p["name"]) if prog else ""
        rec["secs_total"] = round(time.time() - t0, 1)
        history.append(rec)
        d_txt = f" | D {rec['train/d_loss']:.3f}" if "train/d_loss" in rec else ""
        print(f"e{epoch:03d} [{p['name']}] {rec['secs_total']:.0f}s | val SI-SDRi "
              f"{val['val/si_sdr_i']:+.2f} dB (stable {val['val/si_sdr_i_stable']:+.2f} / switch "
              f"{val['val/si_sdr_i_switch']:+.2f}) | picks-att {val['val/picks_att']:.3f} "
              f"(margin {val['val/att_margin']:+.2f} dB) | STOI {val.get('val/stoi', float('nan')):.3f} "
              f"| ear acc {val['val/state_acc']:.3f} | mel {val['val/mel']:.3f}{d_txt}", flush=True)
        if prog_line:
            print(f"   progress: {prog_line}", flush=True)

        (C.CKPT_DIR / "history.json").write_text(json.dumps(history, indent=1))
        with (C.CKPT_DIR / "history.csv").open("w", newline="") as f:
            cw = csv.DictWriter(f, sorted({k for r in history for k in r}))
            cw.writeheader()
            cw.writerows(history)

        save_ckpt(C.CKPT_DIR / "last.pt", nets, step, epoch + 1, best, history)
        save_ckpt(C.CKPT_DIR / f"epoch{epoch:03d}.pt", nets, step, epoch + 1, best, history)
        prune_epoch_ckpts(C.CKPT_DIR, C.KEEP_EPOCH_CKPTS)

        score = val.get(C.MONITOR, float("nan"))
        score = -1e9 if math.isnan(score) else score
        if score > phase_best.get(p["phase"], -1e9):
            phase_best[p["phase"]] = score
            save_ckpt(C.CKPT_DIR / f"phase_{p['phase']}_{p['name']}_best.pt", nets, step,
                      epoch + 1, score, history)
        if score > best:
            best, bad_epochs = score, 0
            save_ckpt(C.CKPT_DIR / "best.pt", nets, step, epoch + 1, best, history)
            print(f"   new best {C.MONITOR} = {best:+.3f} -> best.pt", flush=True)
        else:
            bad_epochs += 1
            if p["phase"] == last_phase and bad_epochs >= C.EARLY_STOP_PATIENCE:
                print(f"   no improvement for {bad_epochs} epochs - stopping", flush=True)
                break

    print(f"\ndone. best {C.MONITOR} = {best:+.3f}   checkpoints in {C.CKPT_DIR}")


if __name__ == "__main__":
    main()
