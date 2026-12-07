"""
SGAD (paper Secs. 2-3) on the left/right AASD dataset.

    Stage 1  EEG + speech encoders pretrained with L_match on isolated 1 s windows: AdamW (weight decay 0.01),
        lr 1e-3, batch 64, pair-swap p = 0.5, 50 epochs, early stopping patience 10.
    Stage 2  encoders frozen; per-window evidence (e_t, delta_t = r_t^(2) - r_t^(1)) extracted once; SGAD trained on
        whole trial streams with L_SGAD = L_dec + 0.5 L_state + 0.05 L_smooth under identical optimisation
        settings, two-window burn-in, early stopping patience 10.
    SGAD W chosen by validation grid search over {5, 10, 15, 20, 25} (paper Sec. 3.3; one SGAD trained per W).
    Test: SGAD accuracy per fold, mean +- std over folds, per-subject accuracy; Sw-F1 and SDL in the JSON.

Comparison on the same frozen evidence (same encoder, so it costs no extra stage-1 training):
  * fixed baselines WD / PBD (K) / EBD (alpha), K and alpha chosen on validation;
  * --variants hsmm: the HSMM decision layer that replaces SGAD (sgad_hsmm.py; no training: dwell prior from the
    training labels, evidence model and tau from validation), causal and with 1 s / 2 s lag, plus a plain HMM;
    reported as "test_hsmm" (causal HSMM) next to the paper's SGAD;
  * --variants improved: SGAD with evidence-aware CSD, scaled delta, confidence term in the gate and a
    positive-weighted L_state (see sgad_model.py), its W also chosen on validation;
  * --crossfit K (> 1): the improved SGAD is trained on OUT-OF-FOLD training margins - the training streams are
    split into K groups (by trial for loto, by stimulus for loao, by subject for si, i.e. like the test
    condition), and each group's delta comes from an encoder trained without it. In-sample margins are far more
    reliable than test margins, so an SGAD trained on them learns to over-trust delta. Costs K extra stage-1
    trainings. e_t stays the final encoder's embedding (embeddings of different encoders are not comparable).

Not specified in the paper (choices made here): validation criterion for early stopping and for selecting W =
validation window accuracy; "batch 64" for SGAD = 64 trial streams;
encoder weight decay 0.01 (FCTNet paper; SGAD's 1e-4 lets FCTNet's activations blow up to NaN);
training stops with an error if L_match ever becomes non-finite;
the gate / state-detector details listed in sgad_model.py; the encoder details listed in sgad_encoders.py.

GPU speed-ups (same model and losses): bf16 mixed precision for the encoders (--no_amp for fp32), fused AdamW,
no per-step GPU->CPU sync, SGAD streams padded once and kept on the GPU, the recursive smoother as a chunked
parallel scan (sgad_model.recursive_smoother).

    python src/sgad/train_sgad.py --encoder cnnt --protocol loao             # all 3 folds
    python src/sgad/train_sgad.py --encoder fctnet --protocol si --folds 0 1 2
"""

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import sgad_config as cfg
from sgad_data import EEGStore, WindowIndex, assign_splits, build_streams, load_cache, n_folds
from sgad_encoders import MatchModel
from sgad_hsmm import run_layers
from sgad_metrics import evaluate
from sgad_model import SGAD, decide_ebd, decide_pbd, decide_wd, sgad_loss, state_labels


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ stage 1
def autocast(enabled):
    """bf16 mixed precision for the encoders (convolutions / attention in bf16, norms and losses in fp32)."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled and torch.cuda.is_available())


@torch.no_grad()
def run_windows(model, store, index, bs=1024, amp=True):
    model.eval()
    bs = max(64, bs * 128 // store.win)                 # same memory as 1 s windows for longer windows
    es, ds = [], []
    for i in range(0, index.n, bs):
        idx = torch.arange(i, min(i + bs, index.n), device=index.labels.device)
        eeg, sp, _, _ = index.batch(store, idx)
        with autocast(amp):
            out = model(eeg, sp)
        es.append(out["e"].float())
        ds.append(out["delta"].float())
    return torch.cat(es), torch.cat(ds)


def train_encoders(model, store, idx_tr, idx_va, args, log):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.enc_lr, weight_decay=args.enc_weight_decay,
                            fused=torch.cuda.is_available())
    best, best_state, bad = -1.0, copy.deepcopy(model.state_dict()), 0     # initial weights until an epoch wins
    for epoch in range(1, args.enc_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(idx_tr.n, device=idx_tr.labels.device)
        tot = torch.zeros((), device=idx_tr.labels.device)                    # summed on the GPU: no per-step sync
        for i in range(0, idx_tr.n, args.enc_batch):
            b = perm[i:i + args.enc_batch]
            eeg, sp, y, _ = idx_tr.batch(store, b)
            sw = torch.rand(len(y), device=y.device) < args.pair_swap               # pair-swap augmentation
            sp = torch.where(sw[:, None, None, None], sp.flip(1), sp)
            y = torch.where(sw, 1 - y, y)
            with autocast(args.amp):
                r = model(eeg, sp)["r"]
            loss = F.cross_entropy(r.float() * args.match_scale, y)                  # CE([r1, r2], y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(b)
        _, d_va = run_windows(model, store, idx_va, amp=args.amp)
        va_acc = float(((d_va > 0).long() == idx_va.labels).float().mean())
        if not np.isfinite(float(tot)):                                     # never train on after a NaN
            raise FloatingPointError(f"stage 1 epoch {epoch}: non-finite L_match - training stopped")
        log(f"  [enc] epoch {epoch:02d} | train L_match {float(tot) / max(1, idx_tr.n):.4f} | "
            f"val window acc {va_acc:.4f} | {time.time() - t0:.0f}s")
        if va_acc > best:
            best, best_state, bad = va_acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                log(f"  [enc] early stopping, best val window acc {best:.4f}")
                break
    model.load_state_dict(best_state)
    return best


# ------------------------------------------------------------------ evidence per stream
def per_stream(streams, index, e, delta, state_r):
    out = []
    sid, pos = index.sid.cpu().numpy(), index.pos.cpu().numpy()
    e, delta = e.cpu(), delta.cpu().numpy()
    order = np.lexsort((pos, sid))
    bounds = np.searchsorted(sid[order], np.arange(len(streams) + 1))
    for k, s in enumerate(streams):
        o = order[bounds[k]:bounds[k + 1]]
        times = s["starts"] / cfg.FS
        out.append({"e": e[o], "delta": delta[o], "y": s["labels"], "t": times, "subj": s["subject"],
                    "s_lab": state_labels(s["labels"], times, state_r)})
    return out


def pad_batch(items, device, burn_in):
    L = max(len(it["y"]) for it in items)
    B, D = len(items), items[0]["e"].shape[1]
    e = torch.zeros(B, L, D)
    delta, y, s = torch.zeros(B, L), torch.zeros(B, L), torch.zeros(B, L)
    valid = torch.zeros(B, L, dtype=torch.bool)
    for i, it in enumerate(items):
        n = len(it["y"])
        e[i, :n] = it["e"]
        delta[i, :n] = torch.as_tensor(it["delta"])
        y[i, :n] = torch.as_tensor(it["y"], dtype=torch.float32)
        s[i, :n] = torch.as_tensor(it["s_lab"])
        valid[i, burn_in:n] = True
    return [t.to(device) for t in (e, delta, y, s, valid)]


class Padded:
    """All streams of one split padded once and kept on the device; a batch is a row selection cut to the
    batch's longest stream (the same tensors pad_batch would build for that batch)."""

    def __init__(self, items, device, burn_in):
        self.items, self.lens = items, [len(it["y"]) for it in items]
        self.t = pad_batch(items, device, burn_in)                  # e, delta, y, s, valid

    def __len__(self):
        return len(self.items)

    def batch(self, rows):
        L = max(self.lens[r] for r in rows)
        r = torch.as_tensor(rows, device=self.t[0].device)
        return [x[r, :L] for x in self.t]


@torch.no_grad()
def sgad_predict(model, data, device, bs=64):
    """data: list of stream items or a Padded -> list of 0/1 decision arrays, one per stream."""
    model.eval()
    if not isinstance(data, Padded):
        data = Padded(data, device, 0)
    preds = []
    for i in range(0, len(data), bs):
        rows = list(range(i, min(i + bs, len(data))))
        e, delta, _, _, _ = data.batch(rows)
        d_hat = (model(e, delta)["d_hat"] > 0).cpu().numpy()
        preds += [d_hat[j, :data.lens[r]].astype(int) for j, r in enumerate(rows)]
    return preds


def acc_of(items, preds):
    return sum(int((it["y"] == p).sum()) for it, p in zip(items, preds)) / sum(len(it["y"]) for it in items)


def train_sgad(tr, va, W, args, device, log, improved=None):
    """tr: Padded train streams (with burn-in), va: Padded validation streams.
    improved: None = paper SGAD, else dict(delta_scale=..., pos_weight=...) for the improved variant."""
    kw = {} if improved is None else {"evidence_in": True, "conf_gate": True, "delta_scale": improved["delta_scale"]}
    pos_weight = 1.0 if improved is None else improved["pos_weight"]
    model = SGAD(cfg.D_MODEL, cfg.D_K, W, cfg.G_MIN, cfg.G_MAX, ablation=args.ablation, **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.sgad_lr, weight_decay=args.weight_decay,
                            fused=torch.cuda.is_available())
    lam_state = 0.0 if args.ablation == "no_state" else cfg.LAMBDA_STATE
    lam_smooth = 0.0 if args.ablation == "no_smooth" else cfg.LAMBDA_SMOOTH
    best, best_state, bad = -1.0, copy.deepcopy(model.state_dict()), 0     # initial weights until an epoch wins
    epochs_run = 0
    rng = random.Random(args.seed)
    for epoch in range(1, args.sgad_epochs + 1):
        epochs_run = epoch
        model.train()
        order = list(range(len(tr)))
        rng.shuffle(order)
        for i in range(0, len(order), args.sgad_batch):
            e, delta, y, s, valid = tr.batch(order[i:i + args.sgad_batch])
            loss, _ = sgad_loss(model(e, delta), y, s, valid, lam_state, lam_smooth, pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        va_acc = acc_of(va.items, sgad_predict(model, va, device))
        if va_acc > best:
            best, best_state, bad = va_acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    log(f"  [{'sgad+' if improved else 'sgad'}] W={W:2d} | best val acc {best:.4f} | epochs {epochs_run}")
    return model, best


def test_sgad(te, sgad, device):
    """SGAD test metrics; accuracy is what gets reported (the rest is kept in the JSON)."""
    preds = sgad_predict(sgad, te, device)
    return evaluate([(it["y"], p, it["t"], it["subj"]) for it, p in zip(te, preds)], cfg.SWITCH_TOL_SEC)


# ------------------------------------------------------------------ fixed baselines
BASELINE_GRID = {"WD": [None], "PBD": list(range(1, 16)), "EBD": [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97]}


def baseline_predict(name, param, items):
    f = {"WD": lambda d: decide_wd(d), "PBD": lambda d: decide_pbd(d, param), "EBD": lambda d: decide_ebd(d, param)}
    return [f[name](np.asarray(it["delta"], dtype=np.float64)) for it in items]


def run_baselines(va, te):
    """WD / PBD / EBD with K / alpha chosen on validation accuracy -> {name: {param, val_acc, test metrics}}."""
    out = {}
    for name, grid in BASELINE_GRID.items():
        val = [(acc_of(va, baseline_predict(name, p, va)), p) for p in grid]
        v, p = max(val, key=lambda x: x[0])
        preds = baseline_predict(name, p, te)
        out[name] = {"param": p, "val_acc": v,
                    "test": evaluate([(it["y"], q, it["t"], it["subj"]) for it, q in zip(te, preds)],
                                    cfg.SWITCH_TOL_SEC)}
    return out


# ------------------------------------------------------------------ cross-fitted training evidence
def crossfit_parts(streams, protocol, K, seed):
    """Group id in [0, K) per training stream; groups mimic the protocol's held-out unit."""
    key = {"loto": lambda s: (s["subject"], s["trial"]), "loao": lambda s: s["code"],
        "si": lambda s: s["subject"]}[protocol]
    keys = sorted({key(s) for s in streams}, key=str)
    random.Random(seed).shuffle(keys)
    group = {k: i % K for i, k in enumerate(keys)}
    return [group[key(s)] for s in streams]


def oof_deltas(args, store, train_streams, idx_va, log):
    """Out-of-fold delta per training stream (list aligned with train_streams)."""
    parts = crossfit_parts(train_streams, args.protocol, args.crossfit, args.seed)
    out = [None] * len(train_streams)
    for k in range(args.crossfit):
        fit = [s for s, p in zip(train_streams, parts) if p != k]
        held = [i for i, p in enumerate(parts) if p == k]
        m = MatchModel(args.encoder, store.n_bands, store.n_ch, store.speech_dim, cfg.D_MODEL).to(store.device)
        tag = f"[enc cf{k + 1}/{args.crossfit}]"
        train_encoders(m, store, WindowIndex(store, fit), idx_va, args, lambda msg: log(msg.replace("[enc]", tag)))
        hs = [train_streams[i] for i in held]
        hi = WindowIndex(store, hs)
        items = per_stream(hs, hi, *run_windows(m, store, hi, amp=args.amp), args.state_r)
        for i, it in zip(held, items):
            out[i] = it["delta"]
        del m
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ one fold
def run_fold(args, fold, streams_all, speech, device, log):
    set_seed(args.seed + fold)
    streams = [dict(s) for s in streams_all]
    desc = assign_splits(streams, args.protocol, fold, cfg)
    names = ["train", "val", "test"] + (["test_losao"] if args.protocol == "si" else [])
    parts = {k: [s for s in streams if s["split"] == k] for k in names}
    log(f"\n########## {desc} | streams " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()))

    store = EEGStore(args.cache_dir, [s for s in streams if s["split"]], speech, args.win, device, args.eeg_on_cpu)
    idx = {k: WindowIndex(store, v) for k, v in parts.items()}
    log("windows " + ", ".join(f"{k} {v.n}" for k, v in idx.items()))

    model = MatchModel(args.encoder, store.n_bands, store.n_ch, store.speech_dim, cfg.D_MODEL).to(device)
    log(f"stage 1: {args.encoder} EEG encoder + speech projection, "
        f"{sum(p.numel() for p in model.parameters()):,} params")
    best_enc = train_encoders(model, store, idx["train"], idx["val"], args, log)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.ckpt_dir, f"{args.run_name}_fold{fold}_encoders.pt"))

    ev = {k: per_stream(parts[k], idx[k], *run_windows(model, store, idx[k], amp=args.amp), args.state_r)
        for k in parts}
    oof = None
    if "improved" in args.variants and args.crossfit > 1:
        log(f"cross-fitting: {args.crossfit} extra encoders for out-of-fold training margins")
        oof = oof_deltas(args, store, parts["train"], idx["val"], log)
    del store, idx
    torch.cuda.empty_cache()

    # validation grid search over W (paper Sec. 3.3): one SGAD per W, the best validation accuracy wins
    tr_p, va_p = Padded(ev["train"], device, cfg.BURN_IN), Padded(ev["val"], device, 0)   # padded once, on GPU
    trained = [(W, *train_sgad(tr_p, va_p, W, args, device, log)) for W in args.w_grid]
    W, sgad, val_acc = max(trained, key=lambda x: x[2])
    log(f"selected SGAD W={W} (val acc {val_acc:.4f})")
    torch.save(sgad.state_dict(), os.path.join(args.ckpt_dir, f"{args.run_name}_fold{fold}_sgad.pt"))

    out = {"fold": fold, "description": desc, "best_val_window_acc": best_enc, "SGAD_W": W,
        "val_acc_per_W": {w: v for w, _, v in trained}}
    tests = [("test", "LOSO" if args.protocol == "si" else args.protocol.upper())]
    if args.protocol == "si":
        tests.append(("test_losao", "LOSAO"))
    for key, name in tests:
        out[key] = test_sgad(ev[key], sgad, device)
        log(f"{name} test: SGAD accuracy {100 * out[key]['acc']:.2f}% ({out[key]['n_windows']} windows)")
    rows = [("SGAD (paper)", val_acc, {k: out[k] for k, _ in tests}, f"W={W}")]

    if "improved" in args.variants:
        tr_items = ev["train"] if oof is None else [dict(it, delta=d) for it, d in zip(ev["train"], oof)]
        d_all = np.concatenate([np.asarray(it["delta"]) for it in tr_items])
        s_all = np.concatenate([it["s_lab"][cfg.BURN_IN:] for it in tr_items])
        imp = {"delta_scale": 1.0 / max(float(d_all.std()), 1e-6),
            "pos_weight": float((1 - s_all).sum() / max(s_all.sum(), 1e-6))}
        log(f"improved SGAD: delta scale {imp['delta_scale']:.2f}, L_state pos_weight {imp['pos_weight']:.2f}, "
            f"training margins {'out-of-fold' if oof is not None else 'in-sample'}")
        tr_i = Padded(tr_items, device, cfg.BURN_IN)
        trained_i = [(w, *train_sgad(tr_i, va_p, w, args, device, log, imp)) for w in args.w_grid]
        Wi, sgad_i, val_i = max(trained_i, key=lambda x: x[2])
        torch.save(sgad_i.state_dict(), os.path.join(args.ckpt_dir, f"{args.run_name}_fold{fold}_sgad_improved.pt"))
        out["SGAD_W_improved"], out["improvements"] = Wi, dict(imp, crossfit=args.crossfit)
        for key, _ in tests:
            out[f"{key}_improved"] = test_sgad(ev[key], sgad_i, device)
        rows.append(
            (
                "SGAD (improved)",
                val_i,
                {k: out[f"{k}_improved"] for k, _ in tests},
                f"W={Wi}",
            )
        )

    if "baselines" in args.variants:
        out["baselines"] = {}
        for key, _ in tests:
            for name, r in run_baselines(ev["val"], ev[key]).items():
                b = out["baselines"].setdefault(name, {"param": r["param"], "val_acc": r["val_acc"]})
                b[key] = r["test"]
        rows.extend(
            (
                name,
                b["val_acc"],
                {k: b[k] for k, _ in tests},
                (
                    ""
                    if b["param"] is None
                    else f"{'K' if name == 'PBD' else 'alpha'}={b['param']}"
                ),
            )
            for name, b in out["baselines"].items()
        )
    if "hsmm" in args.variants:
        layers = run_layers(parts["train"], ev["val"], {k: ev[k] for k, _ in tests}, args.step / cfg.FS,
                            cfg.SWITCH_TOL_SEC)
        out["decision_layers"] = layers
        for key, _ in tests:
            out[f"{key}_hsmm"] = layers["HSMM"][key]
        rows.extend((name, r["val"]["acc"], {k: r[k] for k, _ in tests}, f"tau={r['params']['tau']}")
                    for name, r in layers.items())
    for key, name in tests:
        log(f"  {name} comparison (same frozen evidence)   val acc | test acc | Sw-F1 | FS/trial | SDL (s)")
        for label, v, res, p in rows:
            r = res[key]
            fs = r.get("fs_per_trial", float("nan"))
            log(f"    {label:16s} {p:11s} {100 * v:6.2f}% | {100 * r['acc']:6.2f}% | {r['sw_f1']:.3f} | "
                f"{fs:8.1f} | {r['sdl']:.2f}")
    return out


def summarise(folds, key, title, log, wkey="SGAD_W"):
    accs = np.array([f[key]["acc"] for f in folds]) * 100
    log(f"\n======== {title}: accuracy over {len(folds)} fold(s) ========")
    log("  per fold: " + "  ".join(f"fold {f['fold']} {a:.2f}%" + (f" (W={f[wkey]})" if wkey else "")
                                   for f, a in zip(folds, accs)))
    log(f"  mean +- std: {accs.mean():.2f} +- {accs.std():.2f} %")
    subj = {}
    for f in folds:
        for sname, a in f[key]["per_subject_acc"].items():
            subj.setdefault(sname, []).append(a)
    per_subj = {sname: 100 * float(np.mean(v)) for sname, v in sorted(subj.items(), key=lambda x: int(x[0][1:]))}
    log("  per subject: " + "  ".join(f"{sname}:{a:.1f}" for sname, a in per_subj.items()))
    return {"acc": accs.mean(), "acc_std": accs.std(), "acc_per_fold": accs.tolist(), "acc_per_subject": per_subj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default=cfg.CACHE_DIR)
    ap.add_argument("--speech_file", default=cfg.SPEECH_FILE,
                    help="default: Mel (cache/audio_feats.npz); the paper's wav2vec: cache/sgad/speech_w2v.npz")
    ap.add_argument("--subjects", nargs="+", default=cfg.SUBJECTS)
    ap.add_argument("--encoder", choices=["fctnet", "cnnt", "cnnt_lite"], default="fctnet",
                    help="fctnet = SGAD's EEG encoder (default); cnnt = faithful CNNT (stays at chance on AASD); "
                        "cnnt_lite = lighter non-paper encoder")
    ap.add_argument("--protocol", choices=["loto", "loao", "si"], default="loao",
                    help="si = subject-independent folds, each reporting LOSO and LOSAO")
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="default: every fold of the protocol")
    ap.add_argument("--ablation", choices=["none", "no_csd", "no_agm", "no_state", "no_smooth"], default="none")
    ap.add_argument("--window_sec", type=float, default=cfg.WINDOW_SEC)
    ap.add_argument("--step_sec", type=float, default=cfg.STEP_SEC)
    ap.add_argument("--enc_lr", type=float, default=cfg.ENC_LR)
    ap.add_argument("--enc_batch", type=int, default=cfg.ENC_BATCH)
    ap.add_argument("--enc_epochs", type=int, default=cfg.ENC_EPOCHS)
    ap.add_argument("--sgad_lr", type=float, default=cfg.SGAD_LR)
    ap.add_argument("--sgad_batch", type=int, default=cfg.SGAD_BATCH)
    ap.add_argument("--sgad_epochs", type=int, default=cfg.SGAD_EPOCHS)
    ap.add_argument("--w_grid", type=int, nargs="+", default=cfg.SGAD_W_GRID,
                    help="SGAD causal attention windows searched on validation (paper: 5 10 15 20 25)")
    ap.add_argument("--weight_decay", type=float, default=cfg.WEIGHT_DECAY, help="SGAD layer")
    ap.add_argument("--enc_weight_decay", type=float, default=cfg.ENC_WEIGHT_DECAY, help="encoders (stage 1)")
    ap.add_argument("--patience", type=int, default=cfg.PATIENCE)
    ap.add_argument("--pair_swap", type=float, default=cfg.PAIR_SWAP_P)
    ap.add_argument("--match_scale", type=float, default=1.0,
                    help="multiplier on the correlations inside L_match (paper: raw correlations = 1)")
    ap.add_argument("--state_r", type=float, default=cfg.STATE_R_SEC)
    ap.add_argument("--variants", nargs="+", choices=["paper", "improved", "baselines", "hsmm"],
                    default=["paper", "improved", "baselines", "hsmm"],
                    help="decision layers trained / evaluated on the same frozen evidence (paper SGAD always runs)")
    ap.add_argument("--crossfit", type=int, default=0,
                    help="K > 1: train the improved SGAD on out-of-fold training margins (K extra encoders)")
    ap.add_argument("--no_amp", dest="amp", action="store_false",
                    help="train / run the encoders in fp32 instead of bf16 mixed precision")
    ap.add_argument("--eeg_on_cpu", action="store_true",
                    help="keep the EEG in CPU memory (needs ~2 GB of GPU instead of ~7 GB; slower) - for a shared GPU")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=cfg.RESULTS_DIR)
    ap.add_argument("--ckpt_dir", default=cfg.CHECKPOINT_DIR)
    ap.add_argument("--run_name", default=None)
    args = ap.parse_args()
    args.win = int(round(args.window_sec * cfg.FS))
    args.step = max(1, int(round(args.step_sec * cfg.FS)))
    args.run_name = args.run_name or f"{args.encoder}_{args.protocol}_{cfg.run_tag(args.speech_file, args.window_sec)}" + (
        "" if args.ablation == "none" else f"_{args.ablation}")

    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, f"{args.run_name}.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, speech = load_cache(args.cache_dir, args.speech_file)
    streams = build_streams(meta, speech, args.subjects, args.win, args.step)
    log(f"=== SGAD run {args.run_name} | {vars(args)}")
    log(f"{len(streams)} streams, window {args.win} samples, step {args.step} samples, "
        f"speech features {os.path.basename(args.speech_file)}")

    folds = args.folds if args.folds is not None else list(range(n_folds(args.protocol, cfg)))
    path = os.path.join(args.out_dir, f"{args.run_name}.json")
    results = {}
    if os.path.exists(path):                                         # resume / extend an earlier run
        with open(path) as fh:
            results = {f["fold"]: f for f in json.load(fh)["folds"]}
    for f in folds:
        results[f] = run_fold(args, f, streams, speech, device, log)
        done = [results[k] for k in sorted(results)]
        title = "LOSO" if args.protocol == "si" else args.protocol.upper()
        summary = {"test": summarise(done, "test", title, log)}
        if args.protocol == "si":
            summary["test_losao"] = summarise(done, "test_losao", "LOSAO", log)
        if all("test_hsmm" in d for d in done):
            summary["test_hsmm"] = summarise(done, "test_hsmm", f"{title} (HSMM)", log, None)
            if args.protocol == "si":
                summary["test_losao_hsmm"] = summarise(done, "test_losao_hsmm", "LOSAO (HSMM)", log, None)
        if all("test_improved" in d for d in done):
            summary["test_improved"] = summarise(
                done,
                "test_improved",
                f"{title} (improved SGAD)",
                log,
                "SGAD_W_improved",
            )
            if args.protocol == "si":
                summary["test_losao_improved"] = summarise(done, "test_losao_improved", "LOSAO (improved SGAD)",
                                                        log, "SGAD_W_improved")
        with open(path, "w") as fh:
            json.dump({"args": vars(args), "folds": done, "summary": summary}, fh, indent=2, default=float)
    log(f"Saved {path}")


if __name__ == "__main__":
    main()
