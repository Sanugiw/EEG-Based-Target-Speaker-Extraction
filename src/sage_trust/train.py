"""Training: plain SAGE (baseline) and the two-stage TRUST recipe applied to SAGE.

    PY=../../.venv/bin/python
    $PY train.py --arm baseline --seed 42                    # SAGE exactly as src/sage/sage.ipynb, end-to-end
    $PY train.py --arm trust --seed 42                       # stage 1 (contrastive) + stage 2 (CW gate), TRUST-TSE
    $PY train.py --arm trust --cw none pos posneg            # stage 2 ablations; stage 1 is trained once and reused
    $PY train.py --arm trust --neg any_ear                   # ablation: stage-1 negatives of either ear
    $PY train.py --smoke                                     # 3 subjects, 2 epochs, 20 steps: wiring check only

Outputs: checkpoints/sage_trust/<split>[_tag]/{baseline,s1,trust_<cw>}_seed<k>.pt (best epoch only, no optimizer state)
         results/sage_trust/<split>[_tag]/<name>_seed<k>_history.json
Stage 1 trains F_theta (SAGE feature extractor + latency alignment + 1x1 projection) and the audio encoder H_psi with the
InfoNCE of Eq. 2 and ATTENDED-STREAM negatives. Stage 2 freezes both and trains only SAGE's gate (same architecture, same
loss as the baseline) with the confidence-weighted gate target of model.confidence.
"""
import argparse
import copy
import json
import random
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

import config as C
import data as D
from model import AudioEncoder, SAGE, confidence, estimate_gate_uncertainty, nce_loss, sage_loss, sim

DEV = torch.device(C.DEVICE)
NEG = {True: "", False: "any"}        # arm-name infix: trust_<cw> (same-ear negatives) / trustany_<cw>


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loader(ds, cfg, shuffle, batch=None):
    kw = dict(batch_size=batch or cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers, pin_memory=True)
    if cfg.num_workers:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(ds, **kw)


def to_dev(batch):
    return {k: v.to(DEV, non_blocking=True) for k, v in batch.items()}


def amp(cfg):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cfg.amp and DEV.type == "cuda")


def paths(args, name):
    sub = args.split + (f"_{args.tag}" if args.tag else "")
    ck, rs = C.CKPT_DIR / sub, C.RESULT_DIR / sub
    ck.mkdir(parents=True, exist_ok=True)
    rs.mkdir(parents=True, exist_ok=True)
    return ck / f"{name}_seed{args.seed}.pt", rs / f"{name}_seed{args.seed}_history.json"


# ============================================================================ stage 1: contrastive pre-training
def train_stage1(args, cfg, tr, va):
    ckpt, hist_path = paths(args, "s1" + NEG[cfg.neg_same_ear])
    if ckpt.exists() and not args.force:
        print(f"[stage 1] {ckpt.name} exists, reusing")
        return ckpt
    seed_all(args.seed)
    eeg_net, audio = SAGE(cfg, embed_dim=cfg.embed_dim).to(DEV), AudioEncoder(cfg.embed_dim).to(DEV)
    params = [p for m in eeg_net.encoder_modules() for p in m.parameters()] + list(audio.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.s1_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and DEV.type == "cuda")
    tl = loader(D.Windows(tr, cfg, audio=True, neg=True), cfg, True, cfg.s1_batch)
    vl = loader(D.Windows(va, cfg, audio=True), cfg, False, cfg.s1_batch)
    best, stale, hist = -1.0, 0, []
    for ep in range(1, cfg.s1_epochs + 1):
        t0 = time.time()
        eeg_net.train(), audio.train()
        tot = n = 0
        for step, b in enumerate(tl):
            if args.max_steps and step >= args.max_steps:
                break
            b = to_dev(b)
            with amp(cfg):
                z = eeg_net.embed(b["eeg"])
                m = torch.cat([b["mel_att"][:, None], b["mel_neg"]], 1)                  # (B, 1+K, 80, Ta)
                a = torch.cat([checkpoint(audio, c, use_reentrant=False) for c in m.flatten(0, 1).chunk(8)]).view(m.shape[0], m.shape[1], cfg.embed_dim, -1)
                loss = nce_loss(z, a[:, 0], a[:, 1:], cfg.tau)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot, n = tot + loss.item() * len(z), n + len(z)
        eeg_net.eval(), audio.eval()
        correct = cnt = 0
        with torch.no_grad(), amp(cfg):
            for step, b in enumerate(vl):
                if args.max_steps and step >= args.max_steps:
                    break
                b = to_dev(b)
                z = eeg_net.embed(b["eeg"])
                d = sim(z, audio(b["mel_att"])) - sim(z, audio(b["mel_ign"]))
                correct, cnt = correct + (d > 0).sum().item(), cnt + len(d)
        acc = correct / max(cnt, 1)
        hist.append(dict(epoch=ep, train_nce=tot / max(n, 1), val_select_acc=acc))
        print(f"[stage 1] epoch {ep:02d}  nce {tot / max(n, 1):.4f}  val attended-vs-ignored acc {acc:.4f}  ({time.time() - t0:.0f}s)")
        if acc > best:
            best, stale = acc, 0
            torch.save(dict(eeg={k: v for k, v in eeg_net.state_dict().items() if not k.startswith("gating")},
                            audio=audio.state_dict(), val_select_acc=acc, cfg=asdict(cfg)), ckpt)
        else:
            stale += 1
            if stale >= cfg.s1_patience:
                print("[stage 1] early stop")
                break
    hist_path.write_text(json.dumps(hist, indent=1))
    return ckpt


# ============================================================================ SAGE gate training (baseline and stage 2)
def run_epoch(model, loader_, opt, scaler, cfg, args, audio=None, cw="none", true_labels_only=False):
    """One epoch of the notebook loop. With `audio` (stage 2) the target / weight come from model.confidence; the
    validation pass always uses the TRUE labels and no weights, so every arm is model-selected on the same quantity."""
    training = opt is not None
    model.train(training)
    tot = dict(loss=0.0, gate=0.0, tv=0.0, uncertainty=0.0)
    n = 0
    for step, b in enumerate(loader_):
        if args.max_steps and step >= args.max_steps:
            break
        b = to_dev(b)
        y, valid, weight = b["gate"], torch.ones_like(b["gate"]), None
        with torch.set_grad_enabled(training), amp(cfg):
            out = model(b["eeg"])
            _, unc = estimate_gate_uncertainty(model, b["eeg"], cfg.mc_train)
            if audio is not None and not true_labels_only:
                with torch.no_grad():
                    z = model.proj(out["aligned"])
                    delta = sim(z, audio(b["mel_att"])) - sim(z, audio(b["mel_ign"]))
                y, weight = confidence(delta.float(), y, cfg.kappa, cw)
        loss, comp = sage_loss(out, y, valid, unc, cfg, weight)
        if training:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        bs = len(y)
        n += bs
        for k in tot:
            tot[k] += float(comp[k].detach()) * bs
    return {k: v / max(n, 1) for k, v in tot.items()}


def train_gate(args, cfg, tr, va, name, s1_ckpt=None, cw="none", ft=False):
    ckpt, hist_path = paths(args, name)
    if ckpt.exists() and not args.force:
        print(f"[{name}] {ckpt.name} exists, skipping")
        return ckpt
    seed_all(args.seed)
    audio = None
    if s1_ckpt is None:                                              # baseline: plain end-to-end SAGE
        model = SAGE(cfg).to(DEV)
    else:                                                            # stage 2: frozen F_theta + H_psi, train the gate
        s1 = torch.load(s1_ckpt, map_location=DEV, weights_only=False)
        model = SAGE(cfg, embed_dim=cfg.embed_dim).to(DEV)
        model.load_state_dict(s1["eeg"], strict=False)
        if not ft:
            model.freeze_encoder()
        audio = AudioEncoder(cfg.embed_dim).to(DEV)
        audio.load_state_dict(s1["audio"])
        audio.eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[{name}] trainable parameters: {sum(p.numel() for p in params):,}")
    if ft:                                 # fine-tune variant: pre-trained encoder at a small lr, gate at the SAGE lr
        enc = {id(p) for m in model.encoder_modules() for p in m.parameters()}
        groups = [dict(params=[p for p in params if id(p) in enc], lr=cfg.ft_enc_lr),
                  dict(params=[p for p in params if id(p) not in enc], lr=cfg.lr)]
        opt = torch.optim.Adam(groups, weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and DEV.type == "cuda")
    tl = loader(D.Windows(tr, cfg, audio=audio is not None), cfg, True)       # val is scored on true labels: no audio
    vl = loader(D.Windows(va, cfg), cfg, False)
    best, stale, hist = float("inf"), 0, []
    for ep in range(1, cfg.epochs + 1):
        t0 = time.time()
        trm = run_epoch(model, tl, opt, scaler, cfg, args, audio, cw)
        with torch.no_grad():
            vam = run_epoch(model, vl, None, scaler, cfg, args, audio, cw, true_labels_only=True)
        hist.append(dict(epoch=ep, train=trm, val=vam))
        print(f"[{name}] epoch {ep:03d}  train {trm['loss']:.4f}  val {vam['loss']:.4f}  val gate {vam['gate']:.4f}  ({time.time() - t0:.0f}s)")
        if vam["loss"] < best - 1e-5:
            best, stale = vam["loss"], 0
            torch.save(dict(model_state=copy.deepcopy(model.state_dict()), cfg=asdict(cfg), val_loss=best, cw=cw,
                            embed_dim=cfg.embed_dim if s1_ckpt else None), ckpt)
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"[{name}] early stop")
                break
    hist_path.write_text(json.dumps(hist, indent=1))
    return ckpt


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["baseline", "trust", "all"], default="all")
    ap.add_argument("--cw", nargs="+", default=["posneg"], choices=["none", "pos", "posneg"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=["trial", "stimulus"], default="trial")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--tag", default="")
    ap.add_argument("--neg", choices=["same_ear", "any_ear"], default="same_ear", help="stage-1 negatives (any_ear = ablation)")
    ap.add_argument("--ft", action="store_true", help="stage 2 fine-tunes the pre-trained encoder (arms trustft_*)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max_steps", type=int, default=0, help="cap steps per epoch (smoke tests)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--s1_epochs", type=int)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = C.Cfg()
    if args.smoke:
        args.subjects, args.max_steps, args.tag = ["S1", "S2", "S3"], 20, "smoke"
        cfg.epochs = cfg.s1_epochs = 2
    cfg.neg_same_ear = args.neg == "same_ear"
    cfg.epochs = args.epochs or cfg.epochs
    cfg.s1_epochs = args.s1_epochs or cfg.s1_epochs
    recs = D.load_records(args.subjects)
    tr, va, te = D.make_split(recs, args.split, args.seed)
    print(f"split={args.split} seed={args.seed}: {len(recs)} subjects, listens train/val/test = {len(tr)}/{len(va)}/{len(te)}")
    if args.arm in ("baseline", "all"):
        train_gate(args, cfg, tr, va, "baseline")
    if args.arm in ("trust", "all"):
        s1 = train_stage1(args, cfg, tr, va)
        for cw in args.cw:
            train_gate(args, cfg, tr, va, f"trust{'ft' if args.ft else ''}{NEG[cfg.neg_same_ear]}_{cw}", s1, cw, args.ft)


if __name__ == "__main__":
    main()
