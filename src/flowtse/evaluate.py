"""Evaluate FlowTSE on the test listens: overlapping 2 s windows, scored per true attention segment.

    python evaluate.py --vocoder phase                 # phase-conditioned vocoder, a 2 s window every 1 s
    python evaluate.py                                 # pretrained Vocos (phase invented: use the magnitude metrics)
    python evaluate.py --subjects S1 S8                # some subjects only
    python evaluate.py --enroll_s 2                    # shorter enrollment
    python evaluate.py --max_listens 4 --no_quality    # quick look (own tag, ..._first4)

Every listen (subject x EEG trial) of a stimulus of the split: the mixture left + right is covered by
win_s windows from the subject's first attention marker, one every hop_s (default half the window).
A window's target is the talker the subject attended in it (the majority of the true 179 / 184 labels),
named only by a clean 4 s enrollment of that talker from outside the window. Every listen is rebuilt by
a LABEL-AWARE OVERLAP-ADD: each output sample is the (Hann-weighted) mean over the windows whose target
is the talker the subject attended at that sample, so the output switches where the subject switched
instead of at a window edge. A sample no such window covers falls back to all covering windows and
counts as missed.

The stitched listen is scored per TRUE ATTENTION SEGMENT (switch to switch, >= MIN_SEG_S) and as a
whole, always against the exactly attended talker (metrics at METRIC_SR = 8 kHz):

    mag_si_sdr  SI-SDR of STFT magnitudes vs target (phase-blind)    -> correct / accuracy, margin
    si_sdr      waveform SI-SDR vs target (only meaningful with --vocoder phase) -> correct_wav
    spk_sim     ECAPA cosine of the output with the target talker [paper: SIM] -> correct_spk
    pesq, stoi, estoi

and, at 16 kHz, the metrics of the paper's Table 1 for the output, the mixture and the clean target:

    pesq16 (wide-band), estoi16, ovrl (DNSMOS P.835 overall), dnsmos (DNSMOS P.808), spk_sim (SIM)

The listens are processed --chunk_listens at a time, so memory stays bounded.

Outputs: results/flowtse/<split>_attended_<win>s_hop<h>s_<vocoder>/ segments.csv, summary.json,
streams.npz, wav/
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import config as C
from data import Store, batch_waves, embed, eval_windows, listen_labels, listen_segments, load_ecapa
from metrics import (DNSMOS, mag_si_sdr, paper_metrics_clips, paper_table, si_sdr, summarize, to_metric_sr,
                     window_metrics)
from model import extract, load_model, load_vocoder


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=C.CHECKPOINT)
    p.add_argument("--vocoder", default="vocos", choices=["vocos", "phase"])
    p.add_argument("--vocoder_ckpt", type=Path, default=C.PV_CHECKPOINT)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--win_s", type=float, default=C.WIN_S)
    p.add_argument("--hop_s", type=float, default=None,
                   help="a window every hop_s, shorter than the window (default: half the window)")
    p.add_argument("--subjects", nargs="*", default=None, help="default: all")
    p.add_argument("--enroll_s", type=float, default=C.ENROLL_S)
    p.add_argument("--nfe", type=int, default=C.NFE)
    p.add_argument("--cfg", type=float, default=C.CFG)
    p.add_argument("--sway", type=float, default=C.SWAY)
    p.add_argument("--cfg_null", default=C.CFG_NULL, choices=["enroll", "all"])
    p.add_argument("--method", default=C.ODE_METHOD, choices=["euler", "midpoint"])
    p.add_argument("--metric_sr", type=int, default=C.METRIC_SR, choices=[8000, 16000])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max_listens", type=int, default=None, help="quick runs: first k listens only")
    p.add_argument("--chunk_listens", type=int, default=16, help="listens processed at a time (memory)")
    p.add_argument("--no_quality", action="store_true", help="skip PESQ / STOI / ESTOI (faster)")
    p.add_argument("--no_sim", action="store_true", help="skip the ECAPA speaker-similarity metric")
    p.add_argument("--no_paper", action="store_true",
                   help="skip the paper's 16 kHz metrics (wide-band PESQ, ESTOI, DNSMOS OVRL / P.808)")
    p.add_argument("--save_wavs", type=int, default=4, help="stitched wavs for the first k listens")
    p.add_argument("--tag", default=None)
    p.add_argument("--no_ema", action="store_true")
    a = p.parse_args()
    if a.hop_s is None:
        a.hop_s = a.win_s / 2
    if not 0 < a.hop_s < a.win_s:
        p.error("--hop_s must be shorter than --win_s (overlapping windows)")
    return a


def make_tag(a):
    t = f"{a.split}_attended_{a.win_s:g}s_hop{a.hop_s:g}s_{a.vocoder}"
    for k, d, fmt in (("enroll_s", C.ENROLL_S, "e{:g}s"), ("nfe", C.NFE, "N{}"), ("cfg", C.CFG, "cfg{:g}"),
                      ("sway", C.SWAY, "sway{:g}"), ("cfg_null", C.CFG_NULL, "null-{}"),
                      ("method", C.ODE_METHOD, "{}"), ("metric_sr", C.METRIC_SR, "m{}")):
        if getattr(a, k) != d:
            t += f"_{fmt.format(getattr(a, k))}"
    if a.subjects:
        t += "_" + "-".join(a.subjects)
    if a.max_listens:
        t += f"_first{a.max_listens}"
    return t


def print_paper_tables(tables):
    """[(title, paper table)] -> Table-1-style blocks (Mixture / Clean / FlowTSE x PESQ ... SIM)."""
    f = lambda v: f"{v:6.2f}" if np.isfinite(v) else "   -  "
    cols = ["PESQ", "ESTOI", "SI_SDR", "OVRL", "DNSMOS", "SIM"]
    for title, tab in tables:
        print(f"\npaper metrics (16 kHz), {title}")
        print(f"{'':10s} " + " ".join(f"{c.replace('_', '-'):>6s}" for c in cols))
        for name, v in tab.items():
            print(f"{name:10s} " + " ".join(f(v[c]) for c in cols))


def taper(win):
    """Overlap-add weights of one window: a Hann window shifted by half a sample, so that no weight is
    exactly zero."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(win) + 0.5) / win)


def stitch(est, ws, y, start0, n, weights):
    """Label-aware overlap-add of the window outputs est (k, win) of one listen into its span
    [start0, start0 + n): every sample is the weighted mean over the windows whose target is the
    talker attended there (y); where no covering window has that target, over all covering windows
    (the sample is 'missed'). Returns (stream (n,), matched (n,) bool)."""
    win = len(weights)
    num, den, num_all, den_all = (np.zeros(n) for _ in range(4))
    for e, w in zip(est, ws):
        sl = slice(w["start"] - start0, w["start"] - start0 + win)
        m = (y[sl] == w["side"]) * weights
        num[sl] += m * e
        den[sl] += m
        num_all[sl] += weights * e
        den_all[sl] += weights
    hit = den > 0
    out = np.where(hit, num / np.where(hit, den, 1), num_all / np.maximum(den_all, 1e-12))
    return out.astype(np.float32), hit


def duration_bin(d):
    for i, (lo, hi) in enumerate(((1, 3), (3, 6), (6, 10), (10, 20), (20, 1e9))):
        if d < hi:
            return f"{i} {lo}-{hi} s" if hi < 1e9 else f"{i} >{lo} s"


def main():
    a = parse()
    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    win, hop = int(round(a.win_s * C.SR)), int(round(a.hop_s * C.SR))
    msr = a.metric_sr
    tag = a.tag or make_tag(a)
    out = C.OUT_DIR / tag
    (out / "wav").mkdir(parents=True, exist_ok=True)
    m8, m16 = msr / C.SR, 16000 / C.SR

    store = Store()
    model, ck = load_model(a.ckpt, device, ema=not a.no_ema)
    vocoder = load_vocoder(a.vocoder, device, a.vocoder_ckpt)
    print(f"loaded {a.ckpt} (epoch {ck.get('epoch')}, step {ck.get('step')}); {a.win_s:g} s windows every "
          f"{a.hop_s:g} s, label-aware overlap-add, scored per true attention segment; enrollment {a.enroll_s} s, "
          f"NFE={a.nfe}, CFG={a.cfg} ({a.cfg_null}), vocoder {a.vocoder}")

    listens = {f"{x['subject']}_trial{x['trial']:02d}": x for x in store.listens(a.split, a.subjects)}
    streams = []
    for w in eval_windows(store, a.split, win, a.enroll_s, subjects=a.subjects, stride=hop):
        name = f"{w['subject']}_trial{w['eeg_trial']:02d}"
        if not streams or streams[-1][0] != name:
            streams.append((name, []))
        streams[-1][1].append(w)
    if a.max_listens:
        streams = streams[:a.max_listens]
    n_windows = sum(len(ws) for _, ws in streams)
    print(f"{len(streams)} listens of {len({ws[0]['subject'] for _, ws in streams})} subjects, {n_windows} windows")
    weights = taper(win)

    ecapa = None if a.no_sim else load_ecapa(device)
    dns = None if a.no_paper else DNSMOS()
    if dns is not None:                # mixture / clean paper metrics do not depend on the model: cached
        spans = [[listens[n]["stim"], ws[0]["start"], ws[-1]["start"] + win, listens[n]["subject"], listens[n]["trial"]]
                 for n, ws in streams]
        key = hashlib.md5(json.dumps(spans + [C.MIN_SEG_S, C.MIN_REF_RMS, msr]).encode()).hexdigest()[:16]
        cache = C.CACHE_DIR / f"paper_refs_segments_{key}.npz"
        R_all = dict(np.load(cache)) if cache.exists() else None
        R_new, ng, nl = [], 0, 0                               # segments / listens scored before this chunk

    torch.manual_seed(C.SEED)
    seg_rows, stream_rows = [], []
    kept = dict(names=[], est=[], att=[], mix=[], labels=[], hit=[], bounds=[])
    n_hit = n_all = 0
    for c0 in range(0, len(streams), a.chunk_listens):
        part = streams[c0:c0 + a.chunk_listens]
        pw = [w for _, ws in part for w in ws]
        print(f"  listens {c0 + 1}-{c0 + len(part)} of {len(streams)} ({len(pw)} windows)", flush=True)
        tgt24, itf24, enr, lens = batch_waves(store, pw, win)
        est24 = extract(model, tgt24 + itf24, enr, lens, vocoder, a.vocoder, nfe=a.nfe, cfg=a.cfg, sway=a.sway,
                        cfg_null=a.cfg_null, method=a.method, batch=a.batch).numpy()
        # stitch every listen, cut it into its true attention segments
        g_clips, l_clips, g_rows = ([], [], []), ([], [], []), []
        i = 0
        for name, ws in part:
            x, k = listens[name], len(ws)
            s0 = ws[0]["start"]
            n = ws[-1]["start"] + win - s0
            y = listen_labels(x, s0, n)
            both = np.array(store.src[x["stim"], :, s0:s0 + n], np.float32)
            att = np.where(y == 0, both[0], both[1])
            oth = np.where(y == 0, both[1], both[0])
            mix = both[0] + both[1]
            est, hit = stitch(est24[i:i + k], ws, y, s0, n, weights)
            i += k
            n_hit, n_all = n_hit + int(hit.sum()), n_all + n
            E8, A8, O8, M8 = (to_metric_sr(v, C.SR, msr) for v in (est, att, oth, mix))
            E16, A16, M16 = (to_metric_sr(v, C.SR, 16000) for v in (est, att, mix))
            for j, (sa, sb, side) in enumerate(listen_segments(x, s0, n)):
                q8 = slice(round(sa * m8), round(sb * m8))
                q16 = slice(round(sa * m16), round(sb * m16))
                r = dict(stream=name, subject=x["subject"], eeg_trial=x["trial"], trial_id=x["trial_id"], seg_idx=j,
                         t0_s=sa / C.SR, dur_s=(sb - sa) / C.SR, start_s=(s0 + sa) / C.SR, side=C.SIDES[side],
                         target_gender=store.gender(x["stim"], side), lr_cosine=float(store.lr_cosine[x["stim"]]),
                         coverage=float(hit[sa:sb].mean()), target_rms=float(A8[q8].std()),
                         interf_rms=float(O8[q8].std()))
                r["valid"] = int(r["dur_s"] >= C.MIN_SEG_S and r["target_rms"] > C.MIN_REF_RMS)
                if r["valid"]:
                    r |= window_metrics(
                        E8[q8],
                        A8[q8],
                        O8[q8],
                        sr=msr,
                        with_quality=not a.no_quality,
                    )
                    r["att_si_sdr"] = r["si_sdr"]
                    if ecapa is not None:
                        ee, em = (embed(ecapa, v[q16][None], device)[0] for v in (E16, M16))
                        ft, fi = store.full[x["stim"], side], store.full[x["stim"], 1 - side]
                        r.update(spk_sim=float(ee @ ft), spk_sim_itf=float(ee @ fi), correct_spk=int(ee @ ft > ee @ fi),
                                 mix_spk_sim=float(em @ ft))
                    for c, v in zip(g_clips, (E16[q16], A16[q16], M16[q16])):
                        c.append(v)
                    g_rows.append(r)
                seg_rows.append(r)
            r = dict(stream=name, subject=x["subject"], si_sdr=float(si_sdr(E8, A8)), si_sdr_mix=float(si_sdr(M8, A8)),
                     mag_si_sdr=mag_si_sdr(E8, A8, msr), mag_si_sdr_mix=mag_si_sdr(M8, A8, msr),
                     coverage=float(hit.mean()), n_windows=k)
            r.update(si_sdr_i=r["si_sdr"] - r["si_sdr_mix"], mag_si_sdr_i=r["mag_si_sdr"] - r["mag_si_sdr_mix"],
                     att_si_sdr=r["si_sdr"], att_si_sdr_mix=r["si_sdr_mix"])
            stream_rows.append(r)
            for c, v in zip(l_clips, (E16, A16, M16)):
                c.append(v)
            if len(kept["names"]) < 8:
                d8 = np.minimum(np.arange(len(E8)) * C.SR // msr, n - 1)      # 24 kHz sample of each metric sample
                for key_, v in (("names", name), ("est", E8), ("att", A8), ("mix", M8), ("labels", y[d8]), ("hit", hit[d8]),
                                ("bounds", np.array([(round(sa * m8), round(sb * m8), sd)
                                                     for sa, sb, sd in listen_segments(x, s0, n)]))):
                    kept[key_].append(v)
            if len(stream_rows) <= a.save_wavs:
                peak = max(np.abs(mix).max(), 1e-6) / 0.9
                for lbl, v in (("extracted", est), ("attended", att), ("mixture", mix)):
                    sf.write(out / "wav" / f"{name}_{lbl}.wav", v / peak, C.SR)

        if dns is not None:
            R = None if R_all is None else {
                k: v[ng:ng + len(g_rows)] if k.startswith("g_") else v[nl:nl + len(part)] for k, v in R_all.items()}
            PG, RG = paper_metrics_clips(dns, *g_clips, None if R is None else {k[2:]: v for k, v in R.items() if k[:2] == "g_"})
            PL, RL = paper_metrics_clips(dns, *l_clips, None if R is None else {k[2:]: v for k, v in R.items() if k[:2] == "l_"})
            R_new.append({f"g_{k}": v for k, v in RG.items()} | {f"l_{k}": v for k, v in RL.items()})
            for j, r in enumerate(g_rows):
                r.update({k: float(v[j]) for k, v in PG.items()})
            for j, r in enumerate(stream_rows[-len(part):]):
                r.update({k: float(v[j]) for k, v in PL.items()})
            ng, nl = ng + len(g_rows), nl + len(part)

    keys = list(dict.fromkeys(k for r in seg_rows for k in r))
    with open(out / "segments.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys, restval="")
        wr.writeheader(), wr.writerows(seg_rows)
    if dns is not None and R_all is None:
        np.savez(cache, **{k: np.concatenate([r[k] for r in R_new]) for k in R_new[0]})
    np.savez_compressed(out / "streams.npz", names=np.array(kept["names"]), sr=msr, unit="segments",
                        **{k: np.array(kept[k], dtype=object) for k in ("est", "att", "mix", "labels", "hit", "bounds")})

    # ---------------------------------------------------------------- summary
    valid = [r for r in seg_rows if r["valid"]]
    short = [r for r in seg_rows if r["dur_s"] < C.MIN_SEG_S]
    thr = float(np.median(sorted({r["lr_cosine"] for r in seg_rows})))
    stream_keys = ("si_sdr", "si_sdr_i", "att_si_sdr", "att_si_sdr_mix", "mag_si_sdr", "mag_si_sdr_i", "coverage")
    summary = dict(
        ckpt=str(a.ckpt),
        epoch=ck.get("epoch"),
        split=a.split,
        unit="segments",
        win_s=a.win_s,
        hop_s=a.hop_s,
        labels="true attention",
        enroll_s=a.enroll_s,
        vocoder=a.vocoder,
        nfe=a.nfe,
        cfg=a.cfg,
        sway=a.sway,
        cfg_null=a.cfg_null,
        method=a.method,
        metric_sr=msr,
        min_seg_s=C.MIN_SEG_S,
        subjects=sorted(
            {r["subject"] for r in seg_rows}, key=C.SUBJECTS.index
        ),
        n_listens=len(streams),
        n_windows=n_windows,
        n_segments=len(seg_rows),
        n_valid=len(valid),
        coverage=n_hit / n_all,
        short=dict(
            n=len(short),
            seconds=float(sum(r["dur_s"] for r in short)),
            coverage=(
                float(np.mean([r["coverage"] for r in short]))
                if short
                else float("nan")
            ),
        ),
        overall=summarize(valid),
        by_side=summarize(valid, lambda r: r["side"]),
        by_target_gender=summarize(valid, lambda r: r["target_gender"]),
        similarity_threshold=thr,
        by_similarity=summarize(
            valid,
            lambda r: (
                "similar (lr_cos > median)"
                if r["lr_cosine"] > thr
                else "distinct (lr_cos <= median)"
            ),
        ),
        by_subject=summarize(
            valid,
            lambda r: f"{C.SUBJECTS.index(r['subject']) + 1:02d} {r['subject']}",
        ),
        by_duration=summarize(valid, lambda r: duration_bin(r["dur_s"])),
        streams={
            k: float(np.mean([s[k] for s in stream_rows])) for k in stream_keys
        }
        | {'per_stream': stream_rows},
        paper_table={} if a.no_paper else paper_table(valid),
        paper_table_streams={} if a.no_paper else paper_table(stream_rows),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    o, s = summary["overall"], summary["streams"]
    print(f"\n=== {tag}: {len(valid)} attention segments >= {C.MIN_SEG_S:g} s from {len(streams)} listens "
          f"({n_windows} windows of {a.win_s:g} s every {a.hop_s:g} s) ===")
    print(f"attended time taken from a window of the attended talker: {100 * summary['coverage']:.2f} %   "
          f"(segments < {C.MIN_SEG_S:g} s: {len(short)}, {summary['short']['seconds']:.0f} s, not scored)")
    print(f"accuracy per segment (attended talker picked) {100 * o['acc_wav']:.1f} % (waveform), {100 * o['acc']:.1f} % "
          f"(magnitude); mixture loudness baseline {100 * o['mix_acc']:.1f} %"
          + ("" if a.no_sim else f"; speaker embedding {100 * o['acc_spk']:.1f} %, SIM {o['spk_sim']:.3f}"))
    print(f"SI-SDR {o['si_sdr']:.2f} dB   SI-SDRi {o['si_sdr_i']:.2f} dB   mag SI-SDR {o['mag_si_sdr']:.2f} dB   "
          f"PESQ {o['pesq']:.2f}   STOI {o['stoi']:.3f}   ESTOI {o['estoi']:.3f}"
          + ("   (pretrained Vocos: phase not reconstructed)" if a.vocoder == "vocos" else ""))
    for k, v in summary["by_side"].items():
        print(f"  target {k:5s}: acc {100 * v['acc_wav']:.1f} %  SI-SDR {v['si_sdr']:.2f}  (n={v['n']})")
    print("  by duration: " + ", ".join(f"{k.split(' ', 1)[1]} {v['si_sdr']:.1f} dB (n={v['n']})"
                                       for k, v in summary["by_duration"].items()))
    print(f"whole listens (exactly attended talker): SI-SDR {s['si_sdr']:.2f} dB, SI-SDRi {s['si_sdr_i']:.2f} dB, "
          f"mag SI-SDR {s['mag_si_sdr']:.2f} dB")
    if not a.no_paper:
        print_paper_tables(((f"mean over {len(valid)} attention segments", summary["paper_table"]),
                            (f"whole listens ({len(stream_rows)})", summary["paper_table_streams"])))
    print(f"-> {out}   (plots: python plots.py --eval {tag})")


if __name__ == "__main__":
    main()
