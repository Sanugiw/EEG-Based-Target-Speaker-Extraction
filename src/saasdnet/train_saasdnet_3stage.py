"""
Three-stage SAASDNet training exactly as described in the paper (Sec. 3.3), then streaming evaluation.

  Stage 1  encoder pretraining   : EEG encoder + speech projection + speaker head on isolated windows,
                                   L = L_pair + 0.5*L_spk on e_t.  AdamW, lr 1e-3, batch 128, 30 epochs.
  Stage 2  streaming backbone    : EEG + speech encoders FROZEN, only StreamSAG trained with multi-stream TBPTT
                                   (B=48 parallel trial streams x K=8 windows per step, state carried across
                                   steps and zero-initialised at each trial start, first W=2 windows of every
                                   trial = warm-up, no loss). lr 1e-3, grad-clip 5, ReduceLROnPlateau(0.5, 2,
                                   1e-5), early stopping patience 10.
  Stage 3  joint fine-tuning     : encoders + StreamSAG end-to-end, same streaming protocol, lr 1e-4,
                                   early stopping patience 10.

Test accuracy: stage 1 = non-streaming (window-only) decision; stages 2/3 = streaming decision, the whole trial
stream is run from its first window with the state zero-initialised at the trial start.
Everything the paper does not specify (see README in the chat) keeps the choices made in the model/data code.

    python train_saasdnet_3stage.py --cache_dir ./cache
    python train_saasdnet_3stage.py --stages 3          # re-run only stage 3 (needs stage2_best.pt)
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

import saasd_config as cfg
from saasd_dataset import TBPTTStepDataset, build_datasets, collate, make_tbptt_schedule
from saasdnet_model import SAASDNet

STAGE_NAMES = {1: "encoder pretraining (window-level, non-streaming)",
               2: "StreamSAG pretraining (encoders frozen, TBPTT)",
               3: "joint streaming fine-tuning (TBPTT)"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_loss(out, labels, args):
    """L = L_pair + lambda * L_spk (Eqs. 10-12), + lambda_fuse * L_fused on the fused decision logits.
    out["pair"] already carries the (learnable) correlation scale."""
    y = labels.reshape(-1)
    ls = args.label_smoothing
    l_pair = F.cross_entropy(out["pair"].reshape(-1, 2), y, ignore_index=-100, label_smoothing=ls)
    l_spk = F.cross_entropy(out["spk"].reshape(-1, 2), y, ignore_index=-100, label_smoothing=ls)
    loss = args.pair_weight * l_pair + args.lambda_spk * l_spk
    if out["env"] is not None:
        loss = loss + args.lambda_env * F.cross_entropy(out["env"].reshape(-1, 2), y, ignore_index=-100,
                                                        label_smoothing=ls)
    if args.decision in ("fuse", "spk_env") and args.lambda_fuse > 0:
        loss = loss + args.lambda_fuse * F.cross_entropy(out["logits"].reshape(-1, 2), y, ignore_index=-100,
                                                         label_smoothing=ls)
    return loss


class Meter:
    def __init__(self):
        self.loss, self.n, self.correct = 0.0, 0, 0

    def add(self, loss, out, labels, valid):
        n = int(valid.sum())
        self.loss += loss.item() * n
        self.n += n
        self.correct += int((out["logits"].argmax(-1)[valid] == labels[valid]).sum())

    @property
    def result(self):
        return self.loss / max(self.n, 1), self.correct / max(self.n, 1)


def _step(opt, params, loss, clip):
    opt.zero_grad()
    loss.backward()
    if clip > 0:
        torch.nn.utils.clip_grad_norm_(params, clip)
    opt.step()


def train_epoch_windows(model, loader, device, args, opt, params, clip):
    """Stage 1: independent windows, window-only decision."""
    model.train(True)
    m = Meter()
    for eeg, speech, labels, _ in loader:
        eeg, speech, labels = eeg.to(device), speech.to(device), labels.to(device)
        out = model(eeg, speech, mode="window")
        loss = compute_loss(out, labels, args)
        _step(opt, params, loss, clip)
        m.add(loss.detach(), out, labels, labels != -100)
    return m.result


def train_epoch_tbptt(model, loader, device, args, opt, params, clip):
    """Stages 2/3: multi-stream TBPTT, state carried across steps (detached), reset at trial starts."""
    model.train(True)
    m = Meter()
    state = None
    for eeg, speech, labels, _, reset in loader:
        eeg, speech, labels, reset = eeg.to(device), speech.to(device), labels.to(device), reset.to(device)
        out = model(eeg, speech, mode="stream", state=state, reset=reset)
        valid = labels != -100
        if valid.any():
            loss = compute_loss(out, labels, args)
            _step(opt, params, loss, clip)
            m.add(loss.detach(), out, labels, valid)
        state = tuple(s.detach() for s in out["state"])       # truncate BPTT here
    return m.result


@torch.no_grad()
def run_eval(model, loader, device, args, mode):
    """Whole trial streams (state carried from the first to the last window)."""
    model.eval()
    tot, n_tot = 0.0, 0
    yt, yp, ys, sj, pos, ye = [], [], [], [], [], []
    for eeg, speech, labels, subj in loader:
        eeg, speech, labels = eeg.to(device), speech.to(device), labels.to(device)
        out = model(eeg, speech, mode=mode)
        valid = labels != -100
        n = int(valid.sum())
        if n == 0:
            continue
        loss = compute_loss(out, labels, args)
        tot += loss.item() * n
        n_tot += n
        p = torch.arange(labels.shape[1], device=labels.device)[None].expand_as(labels)
        yt.append(labels[valid].cpu())
        yp.append(out["logits"].argmax(-1)[valid].cpu())
        ys.append(out["spk"].argmax(-1)[valid].cpu())
        if out["env"] is not None:
            ye.append(out["env"].argmax(-1)[valid].cpu())
        sj.append(subj[:, None].expand_as(labels.cpu())[valid.cpu()])
        pos.append(p[valid].cpu())
    yt, yp, ys = torch.cat(yt).numpy(), torch.cat(yp).numpy(), torch.cat(ys).numpy()
    sj, pos = torch.cat(sj).numpy(), torch.cat(pos).numpy()
    post = pos >= args.warmup
    return {"loss": tot / n_tot, "acc": float((yt == yp).mean()), "spk_acc": float((yt == ys).mean()),
            "env_acc": float((yt == torch.cat(ye).numpy()).mean()) if ye else float("nan"),
            "acc_after_warmup": float((yt[post] == yp[post]).mean()),
            "y_true": yt, "y_pred": yp, "subj": sj}


def report(te, subjects, title, warmup):
    names = ["Left", "Right"]
    print(f"\n===== {title} =====")
    print(f"Test loss {te['loss']:.4f} | accuracy (all windows) {te['acc']:.4f} | "
          f"accuracy excluding first {warmup} windows of each trial {te['acc_after_warmup']:.4f} | "
          f"speaker-head accuracy {te['spk_acc']:.4f} | envelope-decoder accuracy {te['env_acc']:.4f}")
    print(classification_report(te["y_true"], te["y_pred"], target_names=names, digits=4))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(te["y_true"], te["y_pred"]))
    per_subject = {}
    for si, s in enumerate(subjects):
        m = te["subj"] == si
        if m.any():
            per_subject[s] = float((te["y_true"][m] == te["y_pred"][m]).mean())
    print("Per-subject test accuracy: " + "  ".join(f"{s}:{a:.3f}" for s, a in per_subject.items()))
    print(f"  mean {np.mean(list(per_subject.values())):.4f}  std {np.std(list(per_subject.values())):.4f}")
    return {"test_loss": te["loss"], "test_accuracy": te["acc"],
            "test_accuracy_after_warmup": te["acc_after_warmup"], "speaker_head_accuracy": te["spk_acc"],
            "per_subject_accuracy": per_subject,
            "classification_report": classification_report(te["y_true"], te["y_pred"], target_names=names,
                                                           output_dict=True),
            "confusion_matrix": confusion_matrix(te["y_true"], te["y_pred"]).tolist()}


def stage_settings(stage, args):
    """Paper values; None/0 = not used in that stage."""
    return {
        1: dict(lr=args.lr1, bs=args.bs1, epochs=args.epochs1, clip=args.clip1, plateau=False, patience=0),
        2: dict(lr=args.lr2, bs=args.bs2, epochs=args.epochs2, clip=args.clip2, plateau=True, patience=10),
        3: dict(lr=args.lr3, bs=args.bs3, epochs=args.epochs3, clip=args.clip3, plateau=False, patience=10),
    }[stage]


def run_stage(stage, model, ds, args, device, subjects):
    sc = stage_settings(stage, args)
    mode = "window" if stage == 1 else "stream"
    ckpt = os.path.join(args.ckpt_dir, f"stage{stage}_best.pt")

    if stage > 1:
        prev = os.path.join(args.ckpt_dir, f"stage{stage - 1}_best.pt")
        if not os.path.exists(prev):
            raise FileNotFoundError(f"{prev} missing - run stage {stage - 1} first")
        model.load_state_dict(torch.load(prev, map_location=device, weights_only=True))
        print(f"Loaded {prev}")

    model.set_encoders_frozen(stage == 2)
    params = list(model.sag.parameters()) if stage == 2 else [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params if p.requires_grad)
    print(f"\n########## STAGE {stage}: {STAGE_NAMES[stage]} | lr={sc['lr']:g} | batch={sc['bs']} | "
          f"clip={sc['clip']} | trainable params={n_train:,}")

    def loader(dataset, batch_size, shuffle):
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=args.workers,
                          collate_fn=collate, persistent_workers=args.workers > 0)

    base = ds["train_win"]                                      # all train streams, any (stream, a, b) loadable
    train_loader = loader(base, sc["bs"], True) if stage == 1 else None     # stages 2/3 build TBPTT loaders
    val_loader = loader(ds["val"], args.eval_batch_size, False)
    test_loader = loader(ds["test"], args.eval_batch_size, False)

    opt = torch.optim.AdamW(params, lr=sc["lr"], weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2, min_lr=1e-5)
             if sc["plateau"] else None)

    best_acc, best_crit, bad, history = -1.0, -1e9, 0, []
    for epoch in range(1, sc["epochs"] + 1):
        t0 = time.time()
        if train_loader is not None:                            # stage 1
            tr_loss, tr_acc = train_epoch_windows(model, train_loader, device, args, opt, params, sc["clip"])
        else:
            schedule = make_tbptt_schedule(base.streams, sc["bs"], args.chunk_len,
                                           random.Random(args.seed * 1000 + epoch))
            step_ds = TBPTTStepDataset(base, schedule, args.warmup)
            step_loader = DataLoader(step_ds, batch_size=None, shuffle=False, num_workers=args.workers)
            tr_loss, tr_acc = train_epoch_tbptt(model, step_loader, device, args, opt, params, sc["clip"])
        va = run_eval(model, val_loader, device, args, mode)
        if sched is not None:
            sched.step(va["loss"])
        print(f"[S{stage}] Epoch {epoch:03d}/{sc['epochs']} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} (spk-head {va['spk_acc']:.4f}) | "
              f"lr {opt.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f}s")
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va["loss"], "val_acc": va["acc"], "val_spk_acc": va["spk_acc"]})
        crit = va["acc"] if args.select == "acc" else -va["loss"]
        if crit > best_crit:
            best_acc, best_crit, bad = va["acc"], crit, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if sc["patience"] and bad >= sc["patience"]:
                print(f"[S{stage}] early stopping (no val-acc gain for {sc['patience']} epochs)")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    te = run_eval(model, test_loader, device, args, mode)
    kind = "non-streaming, window-only decision" if stage == 1 else "streaming decision"
    res = report(te, subjects, f"STAGE {stage} TEST RESULTS ({kind})", args.warmup)
    res.update({"best_val_accuracy": best_acc, "history": history, "mode": mode})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default=cfg.CACHE_DIR)
    ap.add_argument("--subjects", nargs="+", default=cfg.SUBJECTS)
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    # paper values
    ap.add_argument("--lr1", type=float, default=1e-3)
    ap.add_argument("--lr2", type=float, default=1e-3)
    ap.add_argument("--lr3", type=float, default=1e-4)
    ap.add_argument("--bs1", type=int, default=128, help="windows per batch (stage 1)")
    ap.add_argument("--bs2", type=int, default=48, help="parallel trial streams B (stage 2)")
    ap.add_argument("--bs3", type=int, default=48, help="parallel trial streams B (stage 3); lower if OOM")
    ap.add_argument("--epochs1", type=int, default=30)
    ap.add_argument("--epochs2", type=int, default=100, help="upper bound; early stopping decides")
    ap.add_argument("--epochs3", type=int, default=100, help="upper bound; early stopping decides")
    ap.add_argument("--clip1", type=float, default=5.0, help="grad-clip norm (0 = off). Paper: 5 in stage 2")
    ap.add_argument("--clip2", type=float, default=5.0)
    ap.add_argument("--clip3", type=float, default=0.0)
    ap.add_argument("--chunk_len", type=int, default=8, help="K: windows per TBPTT step")
    ap.add_argument("--warmup", type=int, default=2, help="W: warm-up windows per trial (no loss)")
    ap.add_argument("--lambda_spk", type=float, default=0.5)
    ap.add_argument("--pair_scale", type=float, default=cfg.PAIR_SCALE,
                    help="initial (learnable) multiplier on the correlations. Paper: CE on raw correlations (=1)")
    ap.add_argument("--no_power", action="store_true", help="drop the band-power branch (paper-faithful)")
    ap.add_argument("--decision", choices=["pair", "spk", "fuse", "spk_env"], default="fuse",
                    help="pair = correlations only (paper); spk = speaker head only; fuse = both")
    ap.add_argument("--use_env", action="store_true", help="add the low-capacity envelope decoder branch")
    ap.add_argument("--lambda_env", type=float, default=1.0)
    ap.add_argument("--pair_weight", type=float, default=1.0, help="weight of L_pair (paper: 1)")
    ap.add_argument("--lambda_fuse", type=float, default=1.0, help="weight of the CE on the fused decision logits")
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--aug_noise", type=float, default=0.1, help="train-time Gaussian noise std (EEG is z-scored)")
    ap.add_argument("--aug_chdrop", type=float, default=0.1, help="train-time channel dropout prob")
    ap.add_argument("--head_dropout", type=float, default=0.3)
    ap.add_argument("--min_purity", type=float, default=0.8,
                    help="train only: windows whose majority label covers < this fraction get no loss (0 = off)")
    ap.add_argument("--select", choices=["acc", "loss"], default="acc", help="checkpoint / early-stop criterion")
    ap.add_argument("--weight_decay", type=float, default=0.01, help="AdamW default (paper gives none)")
    # data / misc
    ap.add_argument("--window_sec", type=float, default=cfg.WINDOW_SEC)
    ap.add_argument("--overlap", type=float, default=cfg.OVERLAP)
    ap.add_argument("--eval_batch_size", type=int, default=cfg.EVAL_BATCH_SIZE)
    ap.add_argument("--gmr_extra_norm", action="store_true", help="GroupNorm+GELU in GMR (NOT in the paper)")
    ap.add_argument("--workers", type=int, default=cfg.NUM_WORKERS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=os.path.join(cfg.RESULTS_DIR, "results_3stage_v2"))
    ap.add_argument("--ckpt_dir", default=os.path.join(cfg.CHECKPOINT_DIR, "checkpoints_3stage_v2"))
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    win = int(round(args.window_sec * cfg.FS))
    stride = max(1, int(round(win * (1 - args.overlap))))
    ds, info = build_datasets(args.cache_dir, args.subjects, win, stride, args.chunk_len, args.warmup,
                              cfg.SPLIT_SEED, cfg.TRAIN_FRAC, cfg.VAL_FRAC, args.min_purity, split=cfg.SPLIT)
    print(f"Window {win} samples, stride {stride} | trials {info['n_streams']} | windows {info['n_windows']}")
    for k in ("train", "val", "test"):
        print(f"{k} stimuli ({len(info['split_codes'][k])}): {' '.join(info['split_codes'][k])}")

    model = SAASDNet(info["n_bands"], info["n_channels"], info["speech_dim"], cfg.D_MODEL, cfg.N_HEADS,
                     cfg.TEMP_LAYERS, cfg.DROPOUT, cfg.SAG_HIDDEN, cfg.GATE_INIT,
                     gmr_extra_norm=args.gmr_extra_norm, use_power=not args.no_power, decision=args.decision, use_env=args.use_env,
                     pair_scale=args.pair_scale, head_dropout=args.head_dropout,
                     aug_noise=args.aug_noise, aug_chdrop=args.aug_chdrop).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    results = {}
    for stage in sorted(args.stages):
        results[f"stage{stage}"] = run_stage(stage, model, ds, args, device, args.subjects)
        with open(os.path.join(args.out_dir, "3stage_results.json"), "w") as f:
            json.dump({"window_sec": args.window_sec, "split_codes": info["split_codes"], **results}, f, indent=2)

    print("\n================ SUMMARY (test accuracy, all windows) ================")
    for k, v in results.items():
        kind = "non-streaming" if v["mode"] == "window" else "streaming"
        print(f"{k}: {v['test_accuracy']:.4f}  ({kind}; best val {v['best_val_accuracy']:.4f})")
    print(f"Saved: {args.out_dir}/3stage_results.json, checkpoints in {args.ckpt_dir}/")


if __name__ == "__main__":
    main()
