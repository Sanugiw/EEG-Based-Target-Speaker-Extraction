"""Three-stage training (paper Sec. 2.4), each stage resumable from checkpoints/sage_tse/stage<k>_last.pt:

    python train.py --stage 1   # Conv-TasNet alone, -SI-SDR of [left, right] in fixed order (audio of training trials)
    python train.py --stage 2   # separator partly frozen; EEG modules trained with Eq. 9 (+ aux switch BCE)
    python train.py --stage 3   # end to end, lr 1e-5
    python train.py --stage 1 --smoke   # 2 subjects, a few steps (code check)

Best checkpoint per stage by validation SI-SDR: stage<k>_best.pt (weights only); optimizer state only in *_last.pt.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config as C
import data
from model import SAGE, mc_gate, si_sdr, to_audio_rate


def seed_worker(i):
    np.random.seed((torch.initial_seed() + i) % 2 ** 32)


def loader(ds, shuffle, batch):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=C.NUM_WORKERS, drop_last=shuffle,
                      worker_init_fn=seed_worker, persistent_workers=C.NUM_WORKERS > 0, pin_memory=True)


# ================================================================ losses
def stage1_loss(model, mix, src):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mix.is_cuda):
        est = model.sep(mix)
    sdr = si_sdr(est.float(), src).clamp(max=40)           # (B, 2), fixed order: no permutation search
    return -sdr.mean(), sdr.mean(1)


def gated_output(model, b, train):
    """-> s_hat (B, T), eeg output dict, audio-rate target and valid mask."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b["mix"].is_cuda):
        est = model.sep(b["mix"])
    est = est.float()
    out = model.eeg(b["eeg"])
    n = est.shape[-1]
    g = to_audio_rate(out["gate"], n)
    s_hat = g * est[:, 0] + (1 - g) * est[:, 1]
    tgt_side = to_audio_rate(b["gate"][:, None], n, "nearest")
    valid = to_audio_rate(b["valid"][:, None], n, "nearest")
    target = torch.where(tgt_side > 0.5, b["src"][:, 0], b["src"][:, 1])
    return s_hat, out, target, valid


def stage23_loss(model, b):
    s_hat, out, target, valid = gated_output(model, b, True)
    sdr = si_sdr(s_hat * valid, target * valid).clamp(max=40)
    _, u = mc_gate(model.eeg, b["eeg"], C.MC_TRAIN)
    g, p_sw, v = out["gate"][:, 0], out["p_switch"][:, 0], b["valid"]
    dg = (g[:, 1:] - g[:, :-1]).abs()
    pv = v[:, 1:] * v[:, :-1]
    l_tv = ((1 - C.BETA_SW * p_sw[:, 1:]) * dg * pv).sum() / pv.sum().clamp_min(1)          # Eq. 8
    l_smooth = (u[:, 0, 1:] * dg * pv).sum() / pv.sum().clamp_min(1)                        # Eq. 7, R = |dg|
    l_sw = (F.binary_cross_entropy_with_logits(out["switch_logit"][:, 0], b["switch"], reduction="none",
                                               pos_weight=torch.tensor(C.SWITCH_POS_W, device=g.device)) * v
            ).sum() / v.sum().clamp_min(1)
    loss = -sdr.mean() + C.GAMMA_TV * l_tv + C.GAMMA_U * l_smooth + C.SWITCH_W * l_sw
    acc = (((g > 0.5).float() == b["gate"]).float() * v).sum() / v.sum().clamp_min(1)
    return loss, sdr, dict(tv=l_tv.item(), smooth=l_smooth.item(), sw=l_sw.item(), acc=acc.item())


# ================================================================ loops
def to_dev(b, dev):
    if isinstance(b, dict):
        return {k: x.to(dev, non_blocking=True) for k, x in b.items()}
    mix, src = b
    return dict(mix=mix.to(dev, non_blocking=True), src=src.to(dev, non_blocking=True))


@torch.no_grad()
def validate(model, dl, stage, dev, max_batches=None):
    model.eval()
    sdrs, accs = [], []
    for i, b in enumerate(dl):
        if max_batches and i >= max_batches:
            break
        b = to_dev(b, dev)
        if stage == 1:
            _, s = stage1_loss(model, b["mix"], b["src"])
        else:
            s_hat, out, target, valid = gated_output(model, b, False)
            s = si_sdr(s_hat * valid, target * valid)
            v = b["valid"]
            accs.append(((((out["gate"][:, 0] > 0.5).float() == b["gate"]).float() * v).sum() / v.sum()).item())
        sdrs.append(s.cpu())
    model.train()
    return torch.cat(sdrs).mean().item(), (float(np.mean(accs)) if accs else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.smoke:
        C.MICRO, C.BATCH, C.NUM_WORKERS = 2, 4, 0
    torch.manual_seed(C.SEED + a.stage)
    np.random.seed(C.SEED + a.stage)
    torch.backends.cudnn.benchmark = True
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if a.smoke else ""
    last_p, best_p = C.CKPT_DIR / f"{tag}stage{a.stage}_last.pt", C.CKPT_DIR / f"{tag}stage{a.stage}_best.pt"
    log_p = C.CKPT_DIR / f"{tag}stage{a.stage}_log.jsonl"

    D = data.load_all(C.SUBJECTS[:2] if a.smoke else None)
    sp = D["split"]
    model = SAGE().to(dev)
    if a.stage == 1:
        epochs, steps = C.STAGE1_EPOCHS, C.STAGE1_STEPS
        if a.smoke:
            epochs, steps = 2, 3
        tr = loader(data.StimCrops(D, sp["train"], steps * C.MICRO), True, C.MICRO)
        va = loader(data.StimCrops(D, sp["val"]), False, C.MICRO)
        params, lr = model.sep.parameters(), C.LR
    else:
        prev = C.CKPT_DIR / f"{tag}stage{a.stage - 1}_best.pt"
        sd = torch.load(prev, map_location="cpu")["model"]
        if a.stage == 2:
            model.sep.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("sep.")})
            model.sep.freeze_for_stage2()
        else:
            model.load_state_dict(sd)
        print(f"[init] from {prev.name}")
        epochs = C.STAGE2_EPOCHS if a.stage == 2 else C.STAGE3_EPOCHS
        if a.smoke:
            epochs = 2
        tr = loader(data.TrialWindows(D, sp["train"], True), True, C.MICRO)
        va = loader(data.TrialWindows(D, sp["val"], False), False, C.MICRO)
        steps = len(tr) // (C.BATCH // C.MICRO)
        if a.smoke:
            steps = 3
        params, lr = [p for p in model.parameters() if p.requires_grad], (C.LR if a.stage == 2 else C.LR_STAGE3)
    params = list(params)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=C.WEIGHT_DECAY)
    print(f"[stage {a.stage}] trainable {sum(p.numel() for p in params) / 1e6:.2f} M, {steps} steps of "
          f"{C.BATCH} per epoch, lr {lr:g}, {len(tr.dataset)} train / {len(va.dataset)} val items", flush=True)

    start, best, stale = 1, -1e9, 0
    if last_p.exists():
        ck = torch.load(last_p, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best, stale = ck["epoch"] + 1, ck["best"], ck["stale"]
        if a.stage == 2:
            model.sep.freeze_for_stage2()
        print(f"[resume] epoch {start}, best {best:+.2f} dB")

    accum = C.BATCH // C.MICRO
    for ep in range(start, epochs + 1):
        t0, it, run, extra = time.time(), iter(tr), [], {}
        model.train()                   # Conv-TasNet has no BN / dropout; only the EEG side changes mode
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                try:
                    b = next(it)
                except StopIteration:
                    it = iter(tr)
                    b = next(it)
                b = to_dev(b, dev)
                if a.stage == 1:
                    loss, s = stage1_loss(model, b["mix"], b["src"])
                else:
                    loss, s, ex = stage23_loss(model, b)
                    for k, v in ex.items():
                        extra[k] = extra.get(k, 0) + v / (steps * accum)
                (loss / accum).backward()
                run.append(s.mean().item())
            torch.nn.utils.clip_grad_norm_(params, C.GRAD_CLIP)
            opt.step()
            if step % 100 == 0:
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
                print(f"  ep {ep} step {step}/{steps}  train SI-SDR {np.mean(run[-100 * accum:]):+.2f} dB  "
                      f"{(time.time() - t0) / (step + 1):.2f} s/step  peak {mem:.1f} GiB", flush=True)
        v_sdr, v_acc = validate(model, va, a.stage, dev, 3 if a.smoke else None)
        improved = v_sdr > best
        best, stale = (v_sdr, 0) if improved else (best, stale + 1)
        rec = dict(epoch=ep, train_sisdr=float(np.mean(run)), val_sisdr=v_sdr, val_acc=v_acc, best=best,
                   minutes=(time.time() - t0) / 60, **extra)
        print(json.dumps(rec), flush=True)
        with open(log_p, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if improved:
            torch.save({"model": model.state_dict(), "epoch": ep, "val_sisdr": v_sdr}, best_p)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best,
                    "stale": stale}, last_p)
        if stale >= C.PATIENCE[a.stage]:
            print(f"[early stop] no improvement for {stale} epochs")
            break
    print(f"[done] stage {a.stage}: best val SI-SDR {best:+.2f} dB -> {best_p}")


if __name__ == "__main__":
    main()
