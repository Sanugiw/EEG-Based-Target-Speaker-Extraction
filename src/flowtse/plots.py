"""Figures for training and evaluation.

    python plots.py --history                                  # training curves
    python plots.py --eval test_attended_2s_hop1s_phase        # all figures of one evaluation
    python plots.py --compare test_attended_2s_hop1s_vocos test_attended_2s_hop1s_phase
    python plots.py --flow                                     # flow path x_t = (1-t) x0 + t x1 + sway schedule
    python plots.py --flow --reverse                           # also the ODE from one mixture for both targets

Figures go to results/flowtse/<tag>/figs/ (eval), results/flowtse/figs/ (history, compare, flow).

Which reconstruction metric a figure uses: with the phase-conditioned vocoder the waveform SI-SDR;
with the pretrained Vocos the phase-blind magnitude SI-SDR (metrics.py).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

# reference palette (dataviz skill): categorical slots 1/2, status colors, recessive ink
LEFT, RIGHT, THIRD = "#2a78d6", "#eb6834", "#1baf7a"
GOOD, BAD, GRAY = "#0ca30c", "#d03b3b", "#898781"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
SIDE_COLOR = {"left": LEFT, "right": RIGHT}

plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
                     "grid.linewidth": 0.6, "font.size": 10, "axes.titlesize": 11,
                     "legend.frameon": False, "lines.linewidth": 2, "axes.axisbelow": True})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print("  wrote", path)


def _f(x):
    try:
        return float(x)
    except ValueError:
        return x


def load_rows(tag, name="segments.csv"):
    with open(C.OUT_DIR / tag / name) as f:
        return [{k: _f(v) for k, v in r.items()} for r in csv.DictReader(f)]


def primary(summ):
    """(metric, interferer metric, correctness column, accuracy key, improvement key, label)."""
    if summ.get("vocoder") == "phase":
        return "si_sdr", "si_sdr_itf", "correct_wav", "acc_wav", "si_sdr_i", "SI-SDR"
    return "mag_si_sdr", "mag_si_sdr_itf", "correct", "acc", "mag_si_sdr_i", "mag SI-SDR"


def spec_db(x, sr):
    import torch
    n_fft = int(0.032 * sr)
    X = torch.stft(torch.from_numpy(np.asarray(x, np.float32)), n_fft, n_fft // 4, window=torch.hann_window(n_fft),
                   return_complex=True).abs().numpy()
    return 20 * np.log10(X + 1e-5)


def _show_spec(ax, x, sr, vmax, title=None, t0=0.0):
    ax.imshow(spec_db(x, sr), origin="lower", aspect="auto", cmap="magma", vmin=vmax - 70, vmax=vmax,
              extent=[t0, t0 + len(x) / sr, 0, sr / 2000])
    ax.grid(False)
    if title:
        ax.set_title(title, loc="left")
    ax.set_ylabel("kHz")


# ============================================================== training history
def plot_history(path):
    h = json.loads(Path(path).read_text())
    ep = [r["epoch"] for r in h]
    v = [r for r in h if "val/loss" in r]
    ve = [r["epoch"] for r in v]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(ep, [r["train/loss"] for r in h], color=LEFT, label="train")
    ax[0].plot(ve, [r["val/loss"] for r in v], color=RIGHT, marker="o", ms=4, label="val (fixed noise)")
    ax[0].set(title="CFM loss |u - (x1 - x0)|^2", xlabel="epoch", yscale="log")
    ax[0].legend()
    ax[1].plot(ve, [r["val/mag_si_sdr"] for r in v], color=LEFT, marker="o", ms=4, label="mag SI-SDR")
    ax[1].plot(ve, [r["val/mag_si_sdr_i"] for r in v], color=THIRD, marker="o", ms=4, label="mag SI-SDRi")
    ax[1].axhline(0, color=GRAY, lw=1)
    ax1b = ax[1].twinx()
    ax1b.plot(ve, [r["val/mel_l1"] for r in v], color=GRAY, ls="--", label="log-mel L1 (right axis)")
    ax1b.grid(False)
    ax[1].set(title="Validation (2 s windows, true labels, sampled + Vocos)", xlabel="epoch", ylabel="dB")
    ax[1].legend(loc="upper left"), ax1b.legend(loc="lower right")
    ax[2].plot(ve, [100 * r["val/acc"] for r in v], color=INK2, marker="o", ms=4, label="all")
    ax[2].plot(ve, [100 * r["val/acc_left"] for r in v], color=LEFT, label="target left")
    ax[2].plot(ve, [100 * r["val/acc_right"] for r in v], color=RIGHT, label="target right")
    ax[2].axhline(50, color=GRAY, lw=1, ls="--")
    ax[2].set(title="Validation accuracy (attended talker picked)", xlabel="epoch", ylabel="%", ylim=(0, 100))
    ax[2].legend()
    _save(fig, C.OUT_DIR / "figs" / "training_curves.png")


# ============================================================== one evaluation
def plot_eval(tag):
    out = C.OUT_DIR / tag / "figs"
    summ = json.loads((C.OUT_DIR / tag / "summary.json").read_text())
    rows = [r for r in load_rows(tag) if r["valid"]]   # one row per true attention segment
    sr = summ["metric_sr"]
    units, what = "attention segments", "segments"
    key, key_itf, ok, acc, imp, lab = primary(summ)
    sd = np.array([r[key] for r in rows])
    bins = np.linspace(min(-30, np.floor(sd.min())), max(30, np.ceil(sd.max())), 41)

    # 1. distribution split by L/R speaker similarity and by target side
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    thr = summ.get("similarity_threshold", 0.15)
    hi = np.array([r["lr_cosine"] > thr for r in rows])
    for m, c, lb in ((~hi, THIRD, f"L/R ECAPA cosine <= {thr:.3f}"), (hi, BAD, f"L/R ECAPA cosine > {thr:.3f}")):
        if m.any():
            ax[0].hist(sd[m], bins, color=c, alpha=0.75, weights=np.ones(m.sum()) / len(sd),
                       label=f"{lb} ({100 * m.mean():.0f} %)", edgecolor=SURF, linewidth=0.5)
    ax[0].set(title=f"{lab} distribution ({units})", xlabel=f"{lab} [dB]", ylabel=f"fraction of {what}")
    ax[0].legend()
    for side in ("left", "right"):
        m = np.array([r["side"] == side for r in rows])
        if m.any():
            ax[1].hist(sd[m], bins, color=SIDE_COLOR[side], alpha=0.6, weights=np.ones(m.sum()) / m.sum(),
                       label=f"target {side} (n={m.sum()})", edgecolor=SURF, linewidth=0.5)
    ax[1].set(title=f"{lab} by target side", xlabel=f"{lab} [dB]", ylabel="fraction within side")
    ax[1].legend()
    _save(fig, out / "sisdr_hist.png")

    # 2. accuracy and improvement by side / gender, against the mixture-loudness baseline
    groups = [("all", summ["overall"])] + [(f"target {k}", v) for k, v in summ["by_side"].items()] \
        + [(f"target {k}", v) for k, v in summ["by_target_gender"].items()]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    x = np.arange(len(groups))
    has_spk = np.isfinite(summ["overall"].get("acc_spk", np.nan))
    w = 0.27 if has_spk else 0.38
    ax[0].bar(x - w, [100 * g[acc] for _, g in groups], w, color=LEFT, label=f"FlowTSE ({lab})")
    if has_spk:
        ax[0].bar(x, [100 * g["acc_spk"] for _, g in groups], w, color=THIRD, label="FlowTSE (speaker embedding)")
    ax[0].bar(x + (w if has_spk else 0.2), [100 * g["mix_acc"] for _, g in groups], w, color=GRAY,
              label="mixture (no extraction)")
    for xi, (_, g) in zip(x, groups):
        ax[0].text(xi - w, 100 * g[acc] + 1.5, f"{100 * g[acc]:.0f}", ha="center", fontsize=8, color=INK2)
    ax[0].axhline(50, color=GRAY, lw=1, ls="--")
    ax[0].set(xticks=x, xticklabels=[k for k, _ in groups], ylim=(0, 105), ylabel="%",
              title="Accuracy: output closer to target than interferer")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax[1].bar(x, [g[imp] for _, g in groups], 0.6, color=THIRD)
    for xi, (_, g) in zip(x, groups):
        ax[1].text(xi, g[imp] + (0.3 if g[imp] >= 0 else -1.0), f"{g[imp]:.1f}", ha="center", fontsize=8, color=INK2)
    ax[1].axhline(0, color=GRAY, lw=1)
    ax[1].set(xticks=x, xticklabels=[k for k, _ in groups], ylabel="dB", title=f"{lab} improvement over mixture")
    _save(fig, out / "accuracy_by_group.png")

    # 2b. the paper's Table 1 metrics (16 kHz): mixture / clean target / FlowTSE
    pt = summ.get("paper_table") or {}
    if pt:
        cols = [c for c in ("PESQ", "ESTOI", "SI_SDR", "OVRL", "DNSMOS", "SIM") if c in pt["FlowTSE"]]
        fig, ax = plt.subplots(1, len(cols), figsize=(2.8 * len(cols), 3.4))
        for a_, col in zip(ax, cols):
            names = [n for n in ("Mixture", "Clean", "FlowTSE") if np.isfinite(pt[n][col])]
            vals = [pt[n][col] for n in names]
            a_.bar(range(len(names)), vals, 0.6, color=[{"Mixture": GRAY, "Clean": THIRD, "FlowTSE": LEFT}[n] for n in names])
            for xi, v in enumerate(vals):
                a_.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
            a_.set(xticks=range(len(names)), xticklabels=names, title=col.replace("_", "-"))
        fig.suptitle(f"Paper metrics, 16 kHz, mean over {units} (PESQ wide-band; SI-SDR in dB; OVRL = DNSMOS P.835, "
                     "DNSMOS = P.808; SIM = ECAPA cosine with the target)", x=0.01, ha="left", fontsize=10, color=INK2)
        _save(fig, out / "paper_metrics.png")

    # 3. target vs interferer scatter (points above the diagonal = right talker)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for side in ("left", "right"):
        rr = [r for r in rows if r["side"] == side]
        ax.scatter([r[key_itf] for r in rr], [r[key] for r in rr], s=10, alpha=0.6,
                   color=SIDE_COLOR[side], label=f"target {side}", edgecolors="none")
    lo = min(-5, np.floor(min(min(sd), min(r[key_itf] for r in rows)))) if rows else -35
    hi_ = max(5, np.ceil(max(max(sd), max(r[key_itf] for r in rows)))) if rows else 35
    ax.plot((lo, hi_), (lo, hi_), color=GRAY, lw=1, ls="--")
    ax.text(lo + 0.05 * (hi_ - lo), hi_ - 0.08 * (hi_ - lo), "extracted the target", color=INK2, fontsize=8)
    ax.text(lo + 0.55 * (hi_ - lo), lo + 0.05 * (hi_ - lo), "extracted the interferer", color=INK2, fontsize=8)
    ax.set(xlim=(lo, hi_), ylim=(lo, hi_), xlabel=f"{lab} vs interferer [dB]", ylabel=f"{lab} vs target [dB]",
           title="Which talker came out?")
    ax.legend(loc="lower right")
    _save(fig, out / "target_vs_interferer.png")

    # 4. accuracy per subject and vs enrollment distinctiveness
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    subj = summ["by_subject"]
    xs = np.arange(len(subj))
    ax[0].bar(xs, [100 * v[acc] for v in subj.values()], 0.6, color=LEFT, label=f"FlowTSE ({lab})")
    ax[0].plot(xs, [100 * v["mix_acc"] for v in subj.values()], color=GRAY, ls="none", marker="_", ms=12,
               mew=2, label="mixture (no extraction)")
    ax[0].set(xticks=xs, xticklabels=[k.split()[-1] for k in subj], ylabel="accuracy [%]", ylim=(0, 105),
              title="Accuracy per subject (true attention labels)")
    ax[0].tick_params(axis="x", labelsize=8)
    ax[0].axhline(50, color=GRAY, lw=1, ls="--")
    ax[0].legend(loc="lower right", fontsize=8)
    for side in ("left", "right"):
        rr = [r for r in rows if r["side"] == side]
        ax[1].scatter([r["dur_s"] for r in rr], [r[key] for r in rr], s=10, alpha=0.6, color=SIDE_COLOR[side],
                      edgecolors="none", label=f"target {side}")
    ax[1].axhline(0, color=GRAY, lw=1)
    ax[1].set(xscale="log", xlabel="attention segment length [s]", ylabel=f"{lab} [dB]",
              title="Does the length of the attention segment matter?")
    ax[1].legend(fontsize=8)
    _save(fig, out / "accuracy_by_subject_and_duration.png")
    plot_segment_streams(tag, summ, load_rows(tag), out, key, ok, lab)
    print(f"figures in {out}")


def plot_segment_streams(tag, summ, rows, out, key, ok, lab):
    """The first listens with their true attention segments, the samples no window of the attended
    talker covered, the reference, and the overlap-added output; the best, median and worst segment."""
    st = np.load(C.OUT_DIR / tag / "streams.npz", allow_pickle=True)
    sr = summ["metric_sr"]
    by_stream = {}
    for r in rows:
        by_stream.setdefault(r["stream"], []).append(r)
    for j, name in enumerate(st["names"][:3]):
        est, att, mix = st["est"][j], st["att"][j], st["mix"][j]
        hit, bounds = np.asarray(st["hit"][j], bool), st["bounds"][j]
        T = min(len(est), int(20 * sr))           # first 20 s for readability
        vmax = spec_db(mix[:T], sr).max()
        fig, ax = plt.subplots(4, 1, figsize=(14, 9), sharex=True, gridspec_kw=dict(height_ratios=[1, 2, 2, 2]))
        for a0, a1, s in bounds:
            if a0 >= T:
                break
            a1 = min(a1, T)
            ax[0].axvspan(a0 / sr, a1 / sr, color=SIDE_COLOR[C.SIDES[s]], alpha=0.85, lw=0)
            if (a1 - a0) / sr > 0.6:
                ax[0].text((a0 + a1) / 2 / sr, 0.5, "L" if s == 0 else "R", ha="center", va="center", color="white",
                           fontsize=8, fontweight="bold")
        if (~hit[:T]).any():
            ax[0].fill_between(np.arange(T) / sr, 0, 0.2, where=~hit[:T], color=BAD, lw=0)
        ax[0].set_title(f"{name}: attended talker from the true labels (blue L / orange R; red strip = no window of "
                        "the attended talker covers it)", loc="left")
        ax[0].set(ylim=(0, 1)), ax[0].set_yticks([]), ax[0].grid(False)
        _show_spec(ax[1], mix[:T], sr, vmax, "mixture (left + right)")
        _show_spec(ax[2], att[:T], sr, vmax, "reference: attended talker (switches where the subject switched)")
        _show_spec(ax[3], est[:T], sr, vmax, f"FlowTSE output: {summ['win_s']:g} s windows every {summ['hop_s']:g} s, "
                                             f"label-aware overlap-add, {summ['vocoder']} vocoder")
        for r in by_stream.get(name, []):
            if r["valid"] and r["t0_s"] * sr < T:
                xc = (r["t0_s"] + min(r["t0_s"] + r["dur_s"], T / sr)) / 2          # centre of the visible part
                ax[3].text(xc, sr / 2000 * 0.92, f"{r[key]:.0f} dB", ha="center", fontsize=7,
                           color="white", bbox=dict(boxstyle="round,pad=0.15", fc=GOOD if r[ok] else BAD, ec="none"))
        ax[3].set_xlabel(f"time from the first attention marker [s]   (tag on each attention segment: {lab}; "
                         "green = attended talker picked, red = wrong talker)")
        _save(fig, out / f"stream_{name}.png")

    names = list(st["names"])
    cand = sorted([r for r in rows if r["valid"] and r["stream"] in names], key=lambda r: r[key])
    if cand:
        fig, ax = plt.subplots(3, 3, figsize=(12, 8))
        for c, r in enumerate([cand[-1], cand[len(cand) // 2], cand[0]]):
            j = names.index(r["stream"])
            a0 = int(round(r["t0_s"] * sr))
            a1 = a0 + int(min(r["dur_s"], 6.0) * sr)  # at most the first 6 s of the segment
            segs = [st["mix"][j][a0:a1], st["att"][j][a0:a1], st["est"][j][a0:a1]]
            vmax = spec_db(segs[0], sr).max()
            for rr_, (x, lb) in enumerate(zip(segs, ["mixture", "attended talker", "prediction"])):
                _show_spec(ax[rr_, c], x, sr, vmax, (f"{r[key]:.1f} dB {lab}, target {r['side']}, {r['dur_s']:.1f} s\n"
                                                     if rr_ == 0 else "") + lb)
        _save(fig, out / "example_segments.png")


# ============================================================== compare evaluations
def plot_compare(tags):
    S = [json.loads((C.OUT_DIR / t / "summary.json").read_text()) for t in tags]
    nan = float("nan")
    labels = [f"{s['win_s']:g} s windows, hop {s['hop_s']:g} s\nvocoder {s['vocoder']}" for s in S]
    x = np.arange(len(S))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(x, [100 * s["overall"]["acc"] for s in S], color=INK2, marker="o", label="all")
    for side in ("left", "right"):
        ax[0].plot(x, [100 * s["by_side"].get(side, {}).get("acc", nan) for s in S],
                   color=SIDE_COLOR[side], marker="o", label=f"target {side}")
    ax[0].plot(x, [100 * s["overall"].get("acc_spk", nan) for s in S], color=THIRD, marker="s",
               label="speaker-embedding test")
    ax[0].plot(x, [100 * s["overall"]["mix_acc"] for s in S], color=GRAY, ls="--", label="mixture baseline")
    ax[0].set(ylim=(0, 100), ylabel="%", title="Accuracy (attended talker picked)")
    ax[0].legend(fontsize=8)
    ax[1].plot(x, [s["overall"]["si_sdr"] for s in S], color=LEFT, marker="o", label="SI-SDR (waveform)")
    ax[1].plot(x, [s["overall"].get("mag_si_sdr", nan) for s in S], color=THIRD, marker="o", label="mag SI-SDR")
    ax[1].plot(x, [s["streams"]["att_si_sdr"] for s in S], color=RIGHT, marker="o",
               label="whole listen SI-SDR vs attended talker")
    ax[1].axhline(0, color=GRAY, lw=1)
    ax[1].set(ylabel="dB", title="Signal reconstruction")
    ax[1].legend(fontsize=8)
    ax[2].plot(x, [s["overall"]["pesq"] for s in S], color=LEFT, marker="o", label="PESQ")
    ax[2].plot(x, [4.5 * s["overall"]["stoi"] for s in S], color=RIGHT, marker="o", label="STOI x 4.5")
    pt = [s.get("paper_table", {}).get("FlowTSE", {}) for s in S]
    if any(pt):
        ax[2].plot(x, [p.get("PESQ", nan) for p in pt], color=LEFT, ls="--", marker="s", label="PESQ wide-band (16 kHz)")
        ax[2].plot(x, [p.get("OVRL", nan) for p in pt], color=THIRD, marker="o", label="DNSMOS OVRL")
        ax[2].plot(x, [p.get("DNSMOS", nan) for p in pt], color=INK2, marker="o", label="DNSMOS P.808")
    ax[2].set(title="Quality / intelligibility")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set_xticks(x), a.set_xticklabels(labels, fontsize=8)
    _save(fig, C.OUT_DIR / "figs" / "compare.png")
    print(f"{'tag':45s} {'acc%':>6s} {'spk%':>6s} {'SI-SDR':>7s} {'magSDR':>7s} {'PESQ':>5s} {'STOI':>5s}")
    for t, s in zip(tags, S):
        o = s["overall"]
        print(f"{t:45s} {100 * o['acc']:6.1f} {100 * o.get('acc_spk', nan):6.1f} {o['si_sdr']:7.2f} "
              f"{o.get('mag_si_sdr', nan):7.2f} {o['pesq']:5.2f} {o['stoi']:5.3f}")


# ============================================================== flow matching (no evaluation needed)
def _show_mel(ax, mel, title, vmin=-11.5, vmax=2.0):
    ax.imshow(np.asarray(mel), origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)


def plot_flow(trial, start_s, reverse, ckpt):
    """The flow-matching path on our data and (reverse, needs a trained checkpoint) the ODE from one
    mixture under each talker's enrollment. -> figs/flow_path.png, flow_schedule.png, flow_reverse.png"""
    import torch
    from data import Store
    from model import extract, level_gain, load_model, log_mel, sway_times

    store = Store()
    s = store.by_trial()[trial]
    i0 = int(start_s * C.SR)
    left = torch.from_numpy(store.wave(s, 0, i0, C.WIN))[None]
    right = torch.from_numpy(store.wave(s, 1, i0, C.WIN))[None]
    mix = left + right
    g = level_gain(mix)[:, None]
    x1, xm = log_mel(left * g)[0], log_mel(mix * g)[0]

    # probability path (OT): x_t = (1 - t) x0 + t x1, x0 ~ N(0, I)
    torch.manual_seed(0)
    x0 = torch.randn_like(x1)
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig, ax = plt.subplots(1, len(ts) + 1, figsize=(16, 3))
    for k, t in enumerate(ts):
        _show_mel(ax[k], (1 - t) * x0 + t * x1, f"x_t, t={t:g}" + ("  (noise)" if t == 0 else "  (target: left)" if t == 1 else ""))
    _show_mel(ax[-1], xm, "condition: mixture mel")
    fig.suptitle("Flow matching path x_t = (1 - t) x0 + t x1, velocity target x1 - x0   (log mel, 100 bins)",
                 x=0.01, ha="left")
    _save(fig, C.OUT_DIR / "figs" / "flow_path.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    k = np.arange(C.NFE + 1)
    for sw, c in ((0.0, GRAY), (C.SWAY, LEFT)):
        ax[0].plot(k, sway_times(C.NFE, sw, "cpu").numpy(), color=c, marker="o", ms=3, label=f"sway s={sw:g}")
    ax[0].set(xlabel="ODE step", ylabel="t", title=f"Time grid, NFE={C.NFE}")
    ax[0].legend()
    ts_ = sway_times(C.NFE, C.SWAY, "cpu").numpy()
    ax[1].bar(k[:-1], np.diff(ts_), color=THIRD)
    ax[1].set(xlabel="ODE step", ylabel="dt", title="Sway sampling: small steps near t = 0 (noise)")
    ax[1].text(0.5, 0.9, "early steps decide the coarse structure\n(which talker)", transform=ax[1].transAxes,
               color=INK2, fontsize=8, va="top")
    _save(fig, C.OUT_DIR / "figs" / "flow_schedule.png")

    if reverse:
        model, _ = load_model(ckpt)
        rng = np.random.default_rng(0)
        enr, lens = [], []
        for side in (0, 1):
            e0, le, _ = store.eval_enrollment(s, side, i0, C.WIN, rng)
            enr.append(store.wave(s, side, e0, le)), lens.append(le)
        enr = torch.from_numpy(np.stack(enr))
        torch.manual_seed(0)
        _, mel, traj = extract(model, mix.repeat(2, 1), enr, torch.tensor(lens), None, return_mel=True,
                               return_traj=True)
        steps = [0, len(traj) // 4, len(traj) // 2, 3 * len(traj) // 4, len(traj) - 1]
        fig, ax = plt.subplots(2, len(steps) + 1, figsize=(16, 5.5))
        for r, (name, ref) in enumerate((("LEFT", left), ("RIGHT", right))):
            for c, k in enumerate(steps):
                _show_mel(ax[r, c], traj[k][r], f"enrollment={name}: step {k + 1}/{len(traj)}")
            _show_mel(ax[r, -1], log_mel(ref * g)[0], f"ground truth {name}")
        fig.suptitle("FlowTSE ODE from the same mixture and noise, conditioned on each talker's enrollment",
                     x=0.01, ha="left", color=INK2)
        _save(fig, C.OUT_DIR / "figs" / "flow_reverse.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", nargs="?", const=str(C.CKPT_DIR / "history.json"), default=None)
    p.add_argument("--eval", nargs="*", default=[])
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--flow", action="store_true", help="flow path and sway schedule figures")
    p.add_argument("--reverse", action="store_true", help="with --flow: ODE trajectories (needs a checkpoint)")
    p.add_argument("--trial", type=int, default=C.TEST_TRIALS[0], help="--flow: stimulus")
    p.add_argument("--start_s", type=float, default=10.0, help="--flow: window start")
    p.add_argument("--ckpt", default=C.CHECKPOINT, help="--flow --reverse: FlowTSE checkpoint")
    a = p.parse_args()
    if a.history:
        plot_history(a.history)
    for t in a.eval:
        plot_eval(t)
    if a.compare:
        plot_compare(a.compare)
    if a.flow or a.reverse:
        plot_flow(a.trial, a.start_s, a.reverse, a.ckpt)
    if not (a.history or a.eval or a.compare or a.flow or a.reverse):
        p.print_help()


if __name__ == "__main__":
    main()
