"""Training of the three arms (all on 2 s fixed-target windows, stimulus split, known-subject setting).

    PY=../../.venv/bin/python
    $PY -u train.py --arm e2e                  # A  end-to-end: F_theta + G_phi trained jointly with SI-SDR (NeuroHeed-style)
    $PY -u train.py --arm s1                   #    TRUST stage 1: contrastive pre-training of F_theta + H_psi (attended-speaker negatives)
    $PY -u train.py --arm two_none             # B  stage 2 without confidence weighting (F_theta, H_psi frozen)
    $PY -u train.py --arm two_cw               # C  stage 2 with confidence weighting = TRUST-TSE (Eq. 5-6)
    $PY -u train.py --smoke --arm all          # 3 subjects, 20 steps, 2 epochs: wiring and timing check

Every "epoch" is cfg.steps (stage 2 / e2e) or cfg.s1_steps (stage 1) random batches. One line is printed per epoch.
Model selection: stage 1 = validation attended-vs-ignored selection accuracy s(z,a_att) > s(z,a_ign) (paper);
stage 2 / e2e = validation -SI-SDR against the attended reference, unweighted, identical for all arms.
Outputs: checkpoints/trust_tse/<name>_seed<k>.pt (best epoch), results/trust_tse/<name>_seed<k>_history.json
"""
import argparse
import json
import random
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, RandomSampler

import config as C
import data as D
import model as M

DEV = torch.device(C.DEVICE)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def seed_all(seed):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)


def amp():
    return torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda")   # fp16: bf16 LSTMs are ~10x slower here


def to_dev(b):
    return {k: v.to(DEV, non_blocking=True) for k, v in b.items()}


def train_loader(ds, batch, steps, cfg):
    return DataLoader(ds, batch_size=batch, sampler=RandomSampler(ds, replacement=True, num_samples=steps * batch),
                      num_workers=cfg.workers, pin_memory=True, persistent_workers=cfg.workers > 0, prefetch_factor=4 if cfg.workers else None)


def eval_loader(ds, cfg, batch=16):
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=cfg.workers, pin_memory=True)


def paths(args, name):
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    return C.CKPT_DIR / f"{tag}.pt", C.RESULT_DIR / f"{tag}_history.json"


# ============================================================================ stage 1
def train_stage1(args, cfg, tr, va):
    ckpt, hist_path = paths(args, "s1")
    if ckpt.exists() and not args.force:
        print(f"[s1] {ckpt.name} exists, reusing")
        return ckpt
    seed_all(args.seed)
    eeg_net, audio, mel = M.EEGEncoder(cfg).to(DEV), M.AudioEncoder(cfg.eeg_dim).to(DEV), M.MelFront().to(DEV)
    opt = torch.optim.AdamW(list(eeg_net.parameters()) + list(audio.parameters()), lr=cfg.s1_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    steps = args.max_steps or cfg.s1_steps
    dtr = D.Windows(tr, D.window_pool(tr, cfg, cfg.hop_train_s), cfg, neg=True)
    dva = D.Windows(va, D.window_pool(va, cfg, cfg.hop_val_s), cfg)
    vl = eval_loader(dva, cfg, 32)
    best, stale, hist = -1.0, 0, []
    for ep in range(1, (args.epochs or cfg.s1_epochs) + 1):
        t0, tot, n = time.time(), 0.0, 0
        eeg_net.train(), audio.train()
        for b in train_loader(dtr, cfg.s1_batch, steps, cfg):
            b = to_dev(b)
            B, K = b["neg"].shape[:2]
            m = torch.cat([mel(b["s_att"])[:, None], mel(b["neg"].flatten(0, 1)).view(B, K, 80, -1)], 1).flatten(0, 1)
            with amp():
                z = eeg_net(b["eeg"])
                a = torch.cat([checkpoint(audio, c, use_reentrant=False) for c in m.chunk(4)]).view(B, K + 1, cfg.eeg_dim, -1)
                loss = M.nce_loss(z, a[:, 0], a[:, 1:], cfg.tau)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot, n = tot + loss.item() * B, n + B
        eeg_net.eval(), audio.eval()
        ok = cnt = 0
        with torch.no_grad(), amp():
            for i, b in enumerate(vl):
                if args.max_steps and i >= args.max_steps:
                    break
                b = to_dev(b)
                z = eeg_net(b["eeg"])
                d = M.sim(z, audio(mel(b["s_att"]))) - M.sim(z, audio(mel(b["s_ign"])))
                ok, cnt = ok + (d > 0).sum().item(), cnt + len(d)
        acc = ok / max(cnt, 1)
        hist.append(dict(epoch=ep, train_nce=tot / n, val_sel_acc=acc))
        print(f"[s1] epoch {ep:03d}  nce {tot / n:.4f}  val attended-vs-ignored acc {acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best, stale = acc, 0
            torch.save(dict(eeg=eeg_net.state_dict(), audio=audio.state_dict(), val_sel_acc=acc, cfg=asdict(cfg)), ckpt)
        else:
            stale += 1
            if stale >= cfg.s1_patience:
                print("[s1] early stop", flush=True)
                break
    hist_path.write_text(json.dumps(hist, indent=1))
    return ckpt


# ============================================================================ stage 2 / end-to-end
@torch.no_grad()
def validate(net, loader, max_batches=0):
    net.eval()
    sd = cor = n = 0.0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        b = to_dev(b)
        with amp():
            est, _ = net(b["mix"], b["eeg"])
        a, g = M.si_sdr(est, b["s_att"]), M.si_sdr(est, b["s_ign"])
        sd, cor, n = sd + a.sum().item(), cor + (a > g).sum().item(), n + len(a)
    return dict(loss=-sd / n, sdr_att=sd / n, acc=cor / n)


def train_extractor(args, cfg, tr, va, name, s1=None, cw=False):
    ckpt, hist_path = paths(args, name)
    if ckpt.exists() and not args.force:
        print(f"[{name}] {ckpt.name} exists, skipping")
        return ckpt
    seed_all(args.seed)
    net, audio, mel = M.Net(cfg).to(DEV), None, None
    if s1:                                                            # stage 2: frozen F_theta (+ H_psi for the confidence)
        ck = torch.load(s1, map_location=DEV, weights_only=False)
        net.eeg_enc.load_state_dict(ck["eeg"])
        net.freeze_eeg()
        audio, mel = M.AudioEncoder(cfg.eeg_dim).to(DEV), M.MelFront().to(DEV)
        audio.load_state_dict(ck["audio"])
        audio.eval().requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    print(f"[{name}] trainable parameters: {sum(p.numel() for p in params):,}", flush=True)
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    steps = args.max_steps or cfg.steps
    dtr = D.Windows(tr, D.window_pool(tr, cfg, cfg.hop_train_s), cfg)
    vl = eval_loader(D.Windows(va, D.window_pool(va, cfg, cfg.hop_val_s), cfg), cfg)
    best, stale, hist = float("inf"), 0, []
    for ep in range(1, (args.epochs or cfg.epochs) + 1):
        t0, tot, wsum, n = time.time(), 0.0, 0.0, 0
        net.train()
        for b in train_loader(dtr, cfg.batch, steps, cfg):
            b = to_dev(b)
            with amp():
                est, z = net(b["mix"], b["eeg"])
                if cw:                                                # Eq. 3-6 (confidence from the frozen F_theta / H_psi)
                    with torch.no_grad():
                        delta = M.sim(z, audio(mel(b["s_att"]))) - M.sim(z, audio(mel(b["s_ign"])))
                    w = M.confidence(delta, cfg.kappa)
                    ref = torch.where((w >= 0)[:, None], b["s_att"], b["s_ign"])
                    loss = (w.abs() * -M.si_sdr(est, ref)).mean()
                    wsum += (w < 0).float().sum().item()
                else:
                    loss = -M.si_sdr(est, b["s_att"]).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            scaler.step(opt)
            scaler.update()
            tot, n = tot + loss.item() * len(z), n + len(z)
        v = validate(net, vl, 3 if args.max_steps else 0)
        hist.append(dict(epoch=ep, train_loss=tot / n, frac_negative_w=wsum / n if cw else None, **{"val_" + k: x for k, x in v.items()}))
        extra = f"  P(w<0) {wsum / n:.3f}" if cw else ""
        print(f"[{name}] epoch {ep:03d}  train {tot / n:7.3f}  val -SI-SDR {v['loss']:7.3f} (SI-SDR {v['sdr_att']:6.2f} dB)  "
              f"val acc {v['acc']:.4f}{extra}  ({time.time() - t0:.0f}s)", flush=True)
        if v["loss"] < best - 1e-4:
            best, stale = v["loss"], 0
            torch.save(dict(model_state=net.state_dict(), cfg=asdict(cfg), val=v, epoch=ep), ckpt)
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"[{name}] early stop", flush=True)
                break
    hist_path.write_text(json.dumps(hist, indent=1))
    return ckpt


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["e2e", "s1", "two_none", "two_cw", "all"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = C.Cfg()
    if args.smoke:
        args.subjects, args.max_steps, args.epochs, args.tag = ["S1", "S2", "S3"], 20, 2, "smoke"
    recs = [l for l in D.load_records() if not args.subjects or l["subject"] in args.subjects]
    tr, va, te = D.make_split(recs)
    print(f"seed {args.seed}: listens train/val/test = {len(tr)}/{len(va)}/{len(te)}, "
          f"{len({l['subject'] for l in recs})} subjects", flush=True)
    arms = ["e2e", "s1", "two_none", "two_cw"] if args.arm == "all" else [args.arm]
    s1 = None
    for a in arms:
        if a == "e2e":
            train_extractor(args, cfg, tr, va, "e2e")
        elif a == "s1":
            s1 = train_stage1(args, cfg, tr, va)
        else:
            s1 = s1 or paths(args, "s1")[0]
            if not s1.exists():
                raise SystemExit("run --arm s1 first")
            train_extractor(args, cfg, tr, va, a, s1, cw=a == "two_cw")


if __name__ == "__main__":
    main()
