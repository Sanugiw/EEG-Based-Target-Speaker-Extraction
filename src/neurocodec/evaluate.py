"""Evaluate a checkpoint over a split, with the stable-vs-switch breakdown.

    python evaluate.py --split test
    python evaluate.py --split val --ckpt ../../checkpoints/neurocodec/epoch010.pt
    python evaluate.py --split test --subjects S17 S18

Reports, over the chosen split:
  * STOI / ESTOI / SI-SDR / SI-SDRi of the extracted speech vs the attended speaker
  * the same, split into windows that do and do not contain an attention switch
  * SI-SDR as a function of time since the last switch -> how long the model needs to re-lock
  * frame-wise attended-ear accuracy of the EEG state head (chance = 50%)
  * att-unatt: SI-SDR vs the attended minus vs the ignored talker; picks att: how often it is > 0
  * per-subject table

Note the ceiling: the frozen DAC is a generative codec, so even a perfect latent gives a finite
SI-SDR. The "codec ceiling" row re-synthesises the clean attended reference through the codec and
is the number the model should be compared against, not +inf.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import config as C
import data as ND
from codec import FrozenDAC, si_sdr, stoi_batch
from model import load_model


def fmt(v, n=2):
    return "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{n}f}"


@torch.no_grad()
def evaluate(split="test", ckpt=None, subjects=None, batch=8, max_windows=None, device=None,
             stoi_every=4, codec_ceiling=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    index = ND.load_index()
    recs = ND.split_records(index, split)
    if subjects:
        recs = [r for r in recs if r["subject"] in subjects]
    if not recs:
        raise SystemExit(f"no trials in split '{split}'" + (f" for {subjects}" if subjects else ""))
    ear_cond = {r["trial_id"]: r["ear_condition"] for r in recs}

    ds = ND.WindowDataset(recs, train=False)
    if max_windows and max_windows < len(ds.grid):          # strided, so every subject is sampled
        stride = len(ds.grid) / max_windows
        ds.grid = [ds.grid[int(i * stride)] for i in range(max_windows)]
    n = ds.epoch_len = len(ds.grid)
    loader = torch.utils.data.DataLoader(ds, batch, shuffle=False, num_workers=C.NUM_WORKERS,
                                         pin_memory=True)
    codec = FrozenDAC(device)
    model = load_model(ckpt, device)

    rows = []
    for bi, b in enumerate(loader):
        eeg, mix, ref = (b[k].to(device) for k in ("eeg", "mix", "ref"))
        state = b["state"].to(device)
        subj = b["subj"].to(device) if C.SUBJECT_FILM else None
        out = model(codec.encode(mix), eeg, subj)
        est, _ = codec.decode(out["z"], length=ref.shape[-1])

        sdr = si_sdr(est.float(), ref).cpu().numpy()
        sdr_mix = si_sdr(mix, ref).cpu().numpy()
        sdr_other = si_sdr(est.float(), b["other"].to(device)).cpu().numpy()
        ceil = np.full(len(sdr), np.nan)
        if codec_ceiling:
            rec_ref, _ = codec.decode(codec.encode(ref), length=ref.shape[-1])
            ceil = si_sdr(rec_ref.float(), ref).cpu().numpy()
        acc = np.full(len(sdr), np.nan)
        if out["state_logits"] is not None:
            pred, m = out["state_logits"].argmax(-1), state >= 0
            acc = ((pred == state) & m).sum(1).float() / m.sum(1).clamp_min(1).float()
            acc = acc.cpu().numpy()
        do_stoi = (bi % stoi_every == 0)
        for i in range(len(sdr)):
            if float(b["ref_rms"][i]) < C.MIN_REF_RMS:      # ~silent reference -> no valid metric
                continue
            rows.append({
                "subject": C.SUBJECTS[int(b["subj"][i])], "trial_id": int(b["trial_id"][i]),
                "ear_condition": ear_cond[int(b["trial_id"][i])],
                # side attended for most of the window (the left channel is the louder one)
                "attended_side": "right" if (b["state"][i] == 1).sum() > (b["state"][i] == 0).sum() else "left",
                "t0": float(b["t0"][i]), "has_switch": bool(b["has_switch"][i]),
                "si_sdr": float(sdr[i]), "si_sdr_mix": float(sdr_mix[i]),
                "si_sdr_i": float(sdr[i] - sdr_mix[i]), "codec_ceiling": float(ceil[i]),
                # > 0: the output is closer to the attended than to the ignored talker
                "att_margin": float(sdr[i] - sdr_other[i]),
                "picks_attended": float(sdr[i] > sdr_other[i]),
                "state_acc": float(acc[i]),
                "stoi": stoi_batch(est[i:i + 1], ref[i:i + 1], max_items=1) if do_stoi else np.nan,
                "estoi": stoi_batch(est[i:i + 1], ref[i:i + 1], extended=True, max_items=1)
                if do_stoi else np.nan,
            })
        if bi % 20 == 0:
            print(f"  {bi * batch:6d}/{n} windows", flush=True)
    return rows, recs


def summarise(rows, key=None):
    g = defaultdict(list)
    for r in rows:
        g[r[key] if key else "all"].append(r)
    out = {}
    for k, rs in g.items():
        out[k] = {m: float(np.nanmean([r[m] for r in rs]))
                  for m in ("si_sdr", "si_sdr_mix", "si_sdr_i", "codec_ceiling", "state_acc",
                            "stoi", "estoi", "att_margin", "picks_attended")}
        out[k]["n"] = len(rs)
    return out


def time_since_switch(rows, recs, bins=(0, 1, 2, 4, 8, 1e9)):
    """SI-SDR as a function of the time elapsed since the most recent attention switch."""
    sw = {(r["subject"], r["trial_id"]): r["switch_times"] for r in recs}
    buckets = defaultdict(list)
    for r in rows:
        times = sw.get((r["subject"], r["trial_id"]), [])
        mid = r["t0"] + C.WIN_S / 2
        past = [mid - t for t in times if t <= mid]
        d = min(past) if past else None
        if d is None:
            continue
        for a, b in zip(bins, bins[1:]):
            if a <= d < b:
                buckets[(a, b)].append(r["si_sdr"])
                break
    return {f"{a:.0f}-{b:.0f}s" if b < 1e8 else f">{a:.0f}s":
            {"n": len(v), "si_sdr": float(np.mean(v))} for (a, b), v in sorted(buckets.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-windows", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows, recs = evaluate(args.split, args.ckpt, args.subjects, args.batch, args.max_windows)
    overall = summarise(rows)["all"]
    by_switch = summarise(rows, "has_switch")
    by_subject = summarise(rows, "subject")
    by_side = summarise(rows, "attended_side")
    by_cond = summarise(rows, "ear_condition")
    no_s4 = summarise([r for r in rows if r["subject"] != "S4"]).get("all")
    tss = time_since_switch(rows, recs)

    print(f"\n=== {args.split} split: {len(rows)} windows, {len(recs)} trials, "
          f"{len({r['subject'] for r in rows})} subjects ===")
    hdr = f"{'':14s} {'n':>6s} {'STOI':>7s} {'ESTOI':>7s} {'SI-SDR':>8s} {'mixture':>8s} {'SI-SDRi':>8s} {'state acc':>10s} {'att-unatt':>9s} {'picks att':>9s}"
    line = lambda name, m: (f"{name:14s} {m['n']:6d} {fmt(m['stoi'], 3):>7s} {fmt(m['estoi'], 3):>7s} "
                            f"{fmt(m['si_sdr']):>8s} {fmt(m['si_sdr_mix']):>8s} "
                            f"{fmt(m['si_sdr_i']):>8s} {fmt(m['state_acc'], 3):>10s} "
                            f"{fmt(m['att_margin']):>9s} {fmt(m['picks_attended'], 3):>9s}")
    print(hdr)
    print(line("overall", overall))
    for k, name in ((False, "stable"), (True, "with switch")):
        if k in by_switch:
            print(line(name, by_switch[k]))
    for k, m in sorted(by_side.items()):
        print(line(f"attend {k}", m))
    for k, m in sorted(by_cond.items()):
        print(line(k.replace(", right ", "/")[:14], m))
    if no_s4:
        print(line("without S4", no_s4))
    print(f"\ncodec ceiling (re-synthesised clean reference): SI-SDR {fmt(overall['codec_ceiling'])} dB")

    print("\nSI-SDR vs time since the last attention switch:")
    for k, v in tss.items():
        print(f"   {k:>8s}  n={v['n']:5d}  {v['si_sdr']:+.2f} dB")

    print("\nper subject:")
    print(hdr)
    for s in sorted(by_subject, key=lambda x: C.SUBJECTS.index(x)):
        print(line(s, by_subject[s]))

    out = Path(args.out) if args.out else C.OUT_DIR / f"eval_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "ckpt": str(args.ckpt or C.CHECKPOINT),
                               "overall": overall, "by_switch": {str(k): v for k, v in by_switch.items()},
                               "by_subject": by_subject, "by_attended_side": by_side,
                               "by_ear_condition": by_cond, "without_S4": no_s4,
                               "time_since_switch": tss}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
