"""Evaluate DiffSpEx on short windows whose target talker changes from window to window.

    python evaluate.py                                     # test split, 2 s windows, L,R,L,R,...
    python evaluate.py --win_s 1.0                         # same with 1 s windows (window sweep)
    python evaluate.py --schedule eeg --subjects S1 S8     # target = ear the subject attended
    python evaluate.py --schedule alternate --enroll mean  # paper's "60s" embedding variant

Every stimulus of the split is cut into consecutive, non-overlapping windows. Window w gets a
target side from the schedule (alternate: w even -> LEFT talker, w odd -> RIGHT talker), an ECAPA
embedding of that talker from clean enrollment audio outside the window, and the reverse SDE
extracts it from the mixture left + right. Per window we score:

    si_sdr      SI-SDR(estimate, target)                 [paper metric]
    si_sdr_i    improvement over the mixture             [paper metric]
    correct     SI-SDR(est, target) > SI-SDR(est, interferer)  -> "accuracy" (right talker picked)
    pesq, stoi  speech quality / intelligibility vs the target

The windows of each stimulus are stitched back into one 60 s stream (the target talker switching
every window) and written as wav, together with the stitched reference and the mixture.

Outputs: results/diffusion/<tag>/ windows.csv, summary.json, streams.npz, wav/
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import config as C
from dataset import Store, batch_waves, eeg_windows, eval_windows
from extract import extract, load_model
from metrics import si_sdr, window_metrics


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=C.CHECKPOINT)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--win_s", type=float, default=C.WIN_S)
    p.add_argument("--schedule", default="alternate", choices=["alternate", "left", "right", "random", "eeg"])
    p.add_argument("--first", type=int, default=0, help="alternate: side of window 0 (0 left, 1 right)")
    p.add_argument("--subjects", nargs="*", default=None, help="eeg schedule (default: all)")
    p.add_argument("--enroll", default=C.EVAL_ENROLL, choices=["chunk", "mean", "full"])
    p.add_argument("--n_steps", type=int, default=C.N_STEPS)
    p.add_argument("--snr", type=float, default=C.SNR)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max_stimuli", type=int, default=None, help="quick runs: first k stimuli only")
    p.add_argument("--no_quality", action="store_true", help="skip PESQ / STOI (faster)")
    p.add_argument("--save_wavs", type=int, default=4, help="stitched wavs for the first k streams")
    p.add_argument("--tag", default=None)
    p.add_argument("--no_ema", action="store_true")
    return p.parse_args()


def summarize(rows, key_fn=None):
    def agg(rs):
        out = {"n": len(rs)}
        for k in ["si_sdr", "si_sdr_i", "si_sdr_mix", "margin", "correct", "mix_correct", "pesq", "stoi"]:
            v = np.array([r[k] for r in rs], float)
            v = v[np.isfinite(v)]
            out[k if k not in ("correct", "mix_correct") else k.replace("correct", "acc")] = \
                float(v.mean()) if len(v) else float("nan")
        out["si_sdr_median"] = float(np.median([r["si_sdr"] for r in rs])) if rs else float("nan")
        return out
    if key_fn is None:
        return agg(rows)
    groups = {}
    for r in rows:
        groups.setdefault(key_fn(r), []).append(r)
    return {str(k): agg(v) for k, v in sorted(groups.items())}


def main():
    a = parse()
    win = int(round(a.win_s * C.SR))
    tag = a.tag or (f"{a.split}_{a.schedule}_{a.win_s:g}s_{a.enroll}"
                    + ("" if a.n_steps == C.N_STEPS else f"_N{a.n_steps}"))
    out = C.OUT_DIR / tag
    (out / "wav").mkdir(parents=True, exist_ok=True)

    store = Store()
    model, ck = load_model(a.ckpt, ema=not a.no_ema)
    print(f"loaded {a.ckpt} (epoch {ck.get('epoch')}, step {ck.get('step')}); window {a.win_s} s, "
          f"schedule {a.schedule}, enrollment {a.enroll}, N={a.n_steps}")

    # ---------------------------------------------------------------- windows (streams)
    streams = []                     # (name, [window dicts]) - one stitched stream per entry
    if a.schedule == "eeg":
        for subj in a.subjects or C.SUBJECTS:
            ws = eeg_windows(store, subj, a.split, win, a.enroll)
            for k in sorted({w["eeg_trial"] for w in ws}):
                streams.append((f"{subj}_trial{k:02d}", [dict(w, subject=subj) for w in ws if w["eeg_trial"] == k]))
    else:
        ws = eval_windows(store, a.split, win, a.schedule, a.enroll, first=a.first)
        for s in sorted({w["stim"] for w in ws}):
            streams.append((f"trial{int(store.trial_id[s]):03d}", [w for w in ws if w["stim"] == s]))
    if a.max_stimuli:
        streams = streams[:a.max_stimuli]
    allw = [w for _, ws in streams for w in ws]
    print(f"{len(streams)} streams, {len(allw)} windows")

    # ---------------------------------------------------------------- extraction
    tgt, itf, emb = batch_waves(store, allw, win)
    torch.manual_seed(C.SEED)
    est = extract(model, tgt + itf, emb, n_steps=a.n_steps, snr=a.snr, batch=a.batch).numpy()
    tgt, itf = tgt.numpy(), itf.numpy()

    # ---------------------------------------------------------------- per-window metrics
    rows, i = [], 0
    for name, ws in streams:
        for w in ws:
            r = dict(stream=name, trial_id=w["trial_id"], win_idx=w["win_idx"], start_s=w["start"] / C.SR,
                     side=C.SIDES[w["side"]], target_gender=store.gender(w["stim"], w["side"]),
                     lr_cosine=float(store.lr_cosine[w["stim"]]),
                     emb_cos_target=float(w["emb"] @ store.full[w["stim"], w["side"]]),
                     emb_cos_interf=float(w["emb"] @ store.full[w["stim"], 1 - w["side"]]),
                     target_rms=float(tgt[i].std()), interf_rms=float(itf[i].std()),
                     subject=w.get("subject", ""), label_purity=w.get("label_purity", 1.0))
            r["valid"] = int(r["target_rms"] > C.MIN_REF_RMS)
            r.update(window_metrics(est[i], tgt[i], itf[i], with_quality=not a.no_quality))
            mix = tgt[i] + itf[i]
            r["mix_correct"] = int(si_sdr(mix, tgt[i]) > si_sdr(mix, itf[i]))   # loudness baseline
            rows.append(r)
            i += 1
    with open(out / "windows.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0].keys()))
        wr.writeheader(), wr.writerows(rows)

    # ---------------------------------------------------------------- stitched streams
    st_est, st_ref, st_mix, st_side, names, stream_rows, i = [], [], [], [], [], [], 0
    for name, ws in streams:
        k = len(ws)
        e, t, m = est[i:i + k].reshape(-1), tgt[i:i + k].reshape(-1), (tgt[i:i + k] + itf[i:i + k]).reshape(-1)
        sides = np.repeat([w["side"] for w in ws], win)
        i += k
        stream_rows.append(dict(stream=name, si_sdr=float(si_sdr(e, t)), si_sdr_mix=float(si_sdr(m, t)),
                                si_sdr_i=float(si_sdr(e, t) - si_sdr(m, t)), n_windows=k))
        if len(names) < 8:
            names.append(name), st_est.append(e), st_ref.append(t), st_mix.append(m), st_side.append(sides)
        if len(names) <= a.save_wavs and names[-1] == name:
            peak = max(np.abs(m).max(), 1e-6) / 0.9
            for lbl, x in (("extracted", e), ("reference", t), ("mixture", m)):
                sf.write(out / "wav" / f"{name}_{lbl}.wav", x / peak, C.SR)
    contiguous = all(np.all(np.diff([w["start"] for w in ws]) == win) for _, ws in streams[:len(names)])
    np.savez_compressed(out / "streams.npz", names=np.array(names), est=np.array(st_est, dtype=object),
                        ref=np.array(st_ref, dtype=object), mix=np.array(st_mix, dtype=object),
                        side=np.array(st_side, dtype=object), win=win, contiguous=contiguous)

    # ---------------------------------------------------------------- summary
    valid = [r for r in rows if r["valid"]]
    # every stimulus here has L/R ECAPA cosine > 0.15 (the paper's Fig. 3 threshold), so split at the median
    thr = float(np.median(sorted({r["lr_cosine"] for r in rows})))
    summary = dict(
        ckpt=str(a.ckpt), epoch=ck.get("epoch"), split=a.split, win_s=a.win_s, schedule=a.schedule,
        enroll=a.enroll, n_steps=a.n_steps, snr=a.snr, n_windows=len(rows), n_valid=len(valid),
        overall=summarize(valid),
        by_side=summarize(valid, lambda r: r["side"]),
        by_target_gender=summarize(valid, lambda r: r["target_gender"]),
        similarity_threshold=thr,
        by_similarity=summarize(valid, lambda r: "similar (lr_cos > median)" if r["lr_cosine"] > thr
                                else "distinct (lr_cos <= median)"),
        by_subject=summarize(valid, lambda r: r["subject"]) if a.schedule == "eeg" else {},
        streams=dict(si_sdr=float(np.mean([s["si_sdr"] for s in stream_rows])),
                     si_sdr_i=float(np.mean([s["si_sdr_i"] for s in stream_rows])), per_stream=stream_rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    o = summary["overall"]
    print(f"\n=== {tag}: {len(valid)} valid windows of {a.win_s:g} s ===")
    print(f"accuracy (picks target)  {100 * o['acc']:.1f} %   (mixture loudness baseline {100 * o['mix_acc']:.1f} %)")
    print(f"SI-SDR  {o['si_sdr']:.2f} dB (median {o['si_sdr_median']:.2f})   SI-SDRi {o['si_sdr_i']:.2f} dB   "
          f"PESQ {o['pesq']:.2f}   STOI {o['stoi']:.3f}")
    for k, v in summary["by_side"].items():
        print(f"  target {k:5s}: acc {100 * v['acc']:.1f} %  SI-SDR {v['si_sdr']:.2f}  SI-SDRi {v['si_sdr_i']:.2f}  (n={v['n']})")
    print(f"stitched streams: SI-SDR {summary['streams']['si_sdr']:.2f} dB, SI-SDRi {summary['streams']['si_sdr_i']:.2f} dB")
    print(f"-> {out}   (plots: python plots.py --eval {tag})")


if __name__ == "__main__":
    main()
