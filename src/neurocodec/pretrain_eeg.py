"""Stage 0: pretrain the EEG encoder + attended-ear head alone (no codec, no audio).

    python pretrain_eeg.py                         # ~5 min on a 3090
    python pretrain_eeg.py --holdout-subjects S17 S18

The reference model was trained on a static target; ours has to follow switches, so the EEG
encoder is first fitted to the frame-wise 179/184 timeline here. train.py starts its EEG encoder
from the result (config.EEG_PRETRAINED) and fine-tunes it at EEG_LR_SCALE x the learning rate.

It is also the cheapest check that attention is decodable at all. Reported, against the
majority-class baseline rather than 0.50:
  frame accuracy   per 20 ms frame
  window accuracy  majority vote over a 4 s window
  stable / switch  windows without / with an attention switch
  re-lock          how long after a marker the posterior crosses over
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

import config as C
import data as ND
from model import build_eeg_encoder


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = build_eeg_encoder(state_feedback=False)

    def forward(self, eeg, subj=None):
        return self.enc(eeg, C.LAT_WIN, subj)[1]            # (B, Tc, 2) logits


def epoch_pass(loader, model, opt, device, train, switch_times=None):
    model.train(train)
    tot = {"loss": [], "frame": [], "win": [], "frame_sw": [], "frame_st": [],
           "win_sw": [], "win_st": []}
    lat = []
    for b in loader:
        eeg, state = b["eeg"].to(device), b["state"].to(device)
        subj = b["subj"].to(device) if C.SUBJECT_FILM else None
        with torch.set_grad_enabled(train):
            logits = model(eeg, subj)
            loss = nn.functional.cross_entropy(logits.reshape(-1, 2), state.reshape(-1),
                                               ignore_index=-1)
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            opt.step()

        with torch.no_grad():
            pred, m = logits.argmax(-1), state >= 0
            fr = ((pred == state) & m).sum(1).float() / m.sum(1).clamp_min(1)
            # window-level majority vote, scored against the window's dominant true speaker
            maj = (pred.float().mean(1) > .5).long()
            truth = ((state == 1).sum(1) > (state == 0).sum(1)).long()
            wn = (maj == truth).float()
            sw = b["has_switch"].to(device).bool()
            tot.setdefault("truth", []).extend(truth.cpu().tolist())
            tot.setdefault("pred", []).extend(maj.cpu().tolist())
            tot["loss"].append(loss.item())
            tot["frame"] += fr.cpu().tolist()
            tot["win"] += wn.cpu().tolist()
            tot["frame_sw"] += fr[sw].cpu().tolist()
            tot["frame_st"] += fr[~sw].cpu().tolist()
            tot["win_sw"] += wn[sw].cpu().tolist()
            tot["win_st"] += wn[~sw].cpu().tolist()
            if sw.any():                       # posterior cross-over delay inside switch windows
                p = torch.softmax(logits[sw], -1)[..., 1]
                s = state[sw]
                for i in range(len(p)):
                    ch = torch.nonzero(s[i, 1:] != s[i, :-1]).flatten()
                    ch = ch[(s[i, ch] >= 0) & (s[i, ch + 1] >= 0)]
                    if len(ch) != 1:
                        continue
                    k = int(ch[0])
                    after = s[i, k + 1]
                    want = (p[i, k:] > .5) if after == 1 else (p[i, k:] < .5)
                    hit = torch.nonzero(want).flatten()
                    if len(hit):
                        lat.append(float(hit[0]) / C.CODEC_RATE)
    truth, pred = tot.pop("truth", []), tot.pop("pred", [])
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in tot.items()}
    # the honest baseline is the majority class, not 0.50; and a model that always answers the
    # same way can look accurate on an unbalanced split, so report how often it says "speaker 1"
    out["prior"] = float(max(np.mean(truth), 1 - np.mean(truth))) if truth else float("nan")
    out["pred_rate"] = float(np.mean(pred)) if pred else float("nan")
    out["switch_latency_s"] = float(np.median(lat)) if lat else float("nan")
    out["n_latency"] = len(lat)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--val-steps", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=C.NUM_WORKERS)
    ap.add_argument("--holdout-subjects", nargs="*", default=None,
                    help="evaluate cross-subject instead of cross-stimulus")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(C.SEED)
    index = ND.load_index()
    hold = args.holdout_subjects
    tr_recs = ND.split_records(index, "train", holdout_subjects=hold)
    va_recs = ND.split_records(index, "val" if not hold else "test", holdout_subjects=hold)
    if hold:
        va_recs = [r for r in va_recs if r["subject"] in hold]
    tr = ND.WindowDataset(tr_recs, True, args.steps * args.batch, C.SWITCH_OVERSAMPLE, C.SEED)
    va = ND.WindowDataset(va_recs, False, args.val_steps * args.batch, seed=C.SEED + 1)
    kw = dict(num_workers=args.workers, pin_memory=True,
              persistent_workers=args.workers > 0)
    tl = torch.utils.data.DataLoader(tr, args.batch, **kw)
    vl = torch.utils.data.DataLoader(va, args.batch, **kw)
    print(f"train {len(tr_recs)} trials / {len(tr.grid)} windows | "
          f"val {len(va_recs)} trials / {len(va.grid)} windows"
          + (f" | cross-subject holdout {hold}" if hold else " | cross-stimulus split"))

    model = Probe().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    print(f"probe: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params")

    best, hist = 0.0, []
    for e in range(args.epochs):
        t = epoch_pass(tl, model, opt, device, True)
        v = epoch_pass(vl, model, None, device, False)
        sched.step()
        hist.append({"epoch": e, "train": t, "val": v})
        print(f"e{e:03d} train frame {t['frame']:.3f} | val frame {v['frame']:.3f} "
              f"window {v['win']:.3f} (stable {v['win_st']:.3f} / switch {v['win_sw']:.3f}) "
              f"| majority baseline {v['prior']:.3f} says-spk1 {v['pred_rate']:.2f} "
              f"| median re-lock {v['switch_latency_s']:.2f}s", flush=True)
        if v["win"] > best:
            best = v["win"]
            C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.enc.state_dict(), "epoch": e, "val": v}, C.EEG_PRETRAINED)

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / "eeg_pretrain.json").write_text(json.dumps(hist, indent=1))
    last = hist[-1]["val"]
    prior, rate = last["prior"], last["pred_rate"]
    print(f"\nbest window accuracy {best:.3f}   (chance 0.50, majority-class baseline {prior:.3f})")
    if min(rate, 1 - rate) < 0.05:
        print(f"  -> the probe answers the same class {100 * max(rate, 1 - rate):.0f}% of the time: "
              "it has collapsed to the prior and decoded nothing.")
    elif best < max(0.53, prior + 0.02):
        print("  -> attention is NOT decodable from this EEG at this window length.")
    else:
        print("  -> attention is decodable; the EEG branch can usefully condition the codec.")
    print(f"wrote {C.OUT_DIR / 'eeg_pretrain.json'} and {C.EEG_PRETRAINED}")


if __name__ == "__main__":
    main()
