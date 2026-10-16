"""Figures for training and evaluation.

    python plots.py --history                                  # training curves
    python plots.py --eval test_alternate_2s_chunk             # all figures of one evaluation
    python plots.py --compare test_alternate_1s_chunk test_alternate_2s_chunk test_alternate_4s_chunk

Figures go to results/diffusion/<tag>/figs/ (eval), results/diffusion/figs/ (history, compare).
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


def load_rows(tag):
    with open(C.OUT_DIR / tag / "windows.csv") as f:
        return [{k: _f(v) for k, v in r.items()} for r in csv.DictReader(f)]


def spec_db(x, n_fft=256, hop=64):
    import torch
    X = torch.stft(torch.from_numpy(np.asarray(x, np.float32)), n_fft, hop, window=torch.hann_window(n_fft),
                   return_complex=True).abs().numpy()
    return 20 * np.log10(X + 1e-5)


def _show_spec(ax, x, vmax, title=None, t0=0.0):
    S = spec_db(x)
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=vmax - 70, vmax=vmax,
              extent=[t0, t0 + len(x) / C.SR, 0, C.SR / 2000])
    ax.grid(False)
    if title:
        ax.set_title(title, loc="left")
    ax.set_ylabel("kHz")


# ============================================================== training history
def plot_history(path):
    h = json.loads(Path(path).read_text())
    ep = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(ep, [r["train/loss"] for r in h], color=LEFT, label="train")
    v = [r for r in h if "val/loss" in r]
    ax[0].plot([r["epoch"] for r in v], [r["val/loss"] for r in v], color=RIGHT, marker="o", ms=4, label="val")
    ax[0].set(title="Score-matching loss |z_hat - z|^2", xlabel="epoch", yscale="log")
    ax[0].legend()
    ax[1].plot([r["epoch"] for r in v], [r["val/si_sdr"] for r in v], color=LEFT, marker="o", ms=4, label="SI-SDR")
    ax[1].plot([r["epoch"] for r in v], [r["val/si_sdr_i"] for r in v], color=THIRD, marker="o", ms=4, label="SI-SDRi")
    ax[1].axhline(0, color=GRAY, lw=1)
    ax[1].set(title="Validation (2 s windows, sampled)", xlabel="epoch", ylabel="dB")
    ax[1].legend()
    ax[2].plot([r["epoch"] for r in v], [100 * r["val/acc"] for r in v], color=INK2, marker="o", ms=4, label="all")
    ax[2].plot([r["epoch"] for r in v], [100 * r["val/acc_left"] for r in v], color=LEFT, label="target left")
    ax[2].plot([r["epoch"] for r in v], [100 * r["val/acc_right"] for r in v], color=RIGHT, label="target right")
    ax[2].axhline(50, color=GRAY, lw=1, ls="--")
    ax[2].set(title="Validation accuracy (target picked)", xlabel="epoch", ylabel="%", ylim=(0, 100))
    ax[2].legend()
    _save(fig, C.OUT_DIR / "figs" / "training_curves.png")


# ============================================================== one evaluation
def plot_eval(tag):
    out = C.OUT_DIR / tag / "figs"
    rows = [r for r in load_rows(tag) if r["valid"]]
    summ = json.loads((C.OUT_DIR / tag / "summary.json").read_text())
    win_s = summ["win_s"]
    sd = np.array([r["si_sdr"] for r in rows])
    bins = np.linspace(-30, 30, 41)

    # 1. SI-SDR distribution split by L/R speaker similarity (paper Fig. 3) and by target side
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    thr = summ.get("similarity_threshold", 0.15)
    hi = np.array([r["lr_cosine"] > thr for r in rows])
    for m, c, lab in ((~hi, THIRD, f"L/R ECAPA cosine <= {thr:.3f}"), (hi, BAD, f"L/R ECAPA cosine > {thr:.3f}")):
        if m.any():
            ax[0].hist(sd[m], bins, color=c, alpha=0.75, weights=np.ones(m.sum()) / len(sd),
                       label=f"{lab} ({100 * m.mean():.0f} %)", edgecolor=SURF, linewidth=0.5)
    ax[0].set(title=f"SI-SDR distribution ({win_s:g} s windows)", xlabel="SI-SDR [dB]", ylabel="fraction of windows")
    ax[0].legend()
    for side in ("left", "right"):
        m = np.array([r["side"] == side for r in rows])
        if m.any():
            ax[1].hist(sd[m], bins, color=SIDE_COLOR[side], alpha=0.6, weights=np.ones(m.sum()) / m.sum(),
                       label=f"target {side} (n={m.sum()})", edgecolor=SURF, linewidth=0.5)
    ax[1].set(title="SI-SDR by target side", xlabel="SI-SDR [dB]", ylabel="fraction within side")
    ax[1].legend()
    _save(fig, out / "sisdr_hist.png")

    # 2. accuracy and SI-SDRi by side / gender, against the mixture-loudness baseline
    groups = [("all", summ["overall"])] + [(f"target {k}", v) for k, v in summ["by_side"].items()] \
        + [(f"target {k}", v) for k, v in summ["by_target_gender"].items()]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    x = np.arange(len(groups))
    ax[0].bar(x - 0.2, [100 * g["acc"] for _, g in groups], 0.38, color=LEFT, label="DiffSpEx")
    ax[0].bar(x + 0.2, [100 * g["mix_acc"] for _, g in groups], 0.38, color=GRAY, label="mixture (no extraction)")
    for xi, (_, g) in zip(x, groups):
        ax[0].text(xi - 0.2, 100 * g["acc"] + 1.5, f"{100 * g['acc']:.0f}", ha="center", fontsize=8, color=INK2)
    ax[0].axhline(50, color=GRAY, lw=1, ls="--")
    ax[0].set(xticks=x, xticklabels=[k for k, _ in groups], ylim=(0, 105), ylabel="%",
              title="Accuracy: output closer to target than interferer")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax[1].bar(x, [g["si_sdr_i"] for _, g in groups], 0.6, color=THIRD)
    for xi, (_, g) in zip(x, groups):
        ax[1].text(xi, g["si_sdr_i"] + (0.3 if g["si_sdr_i"] >= 0 else -1.0), f"{g['si_sdr_i']:.1f}",
                   ha="center", fontsize=8, color=INK2)
    ax[1].axhline(0, color=GRAY, lw=1)
    ax[1].set(xticks=x, xticklabels=[k for k, _ in groups], ylabel="dB", title="SI-SDR improvement over mixture")
    _save(fig, out / "accuracy_by_group.png")

    # 3. target vs interferer SI-SDR scatter (points above the diagonal = right talker)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for side in ("left", "right"):
        rr = [r for r in rows if r["side"] == side]
        ax.scatter([r["si_sdr_itf"] for r in rr], [r["si_sdr"] for r in rr], s=10, alpha=0.6,
                   color=SIDE_COLOR[side], label=f"target {side}", edgecolors="none")
    lim = (-35, 35)
    ax.plot(lim, lim, color=GRAY, lw=1, ls="--")
    ax.text(-30, 28, "extracted the target", color=INK2, fontsize=8)
    ax.text(5, -30, "extracted the interferer", color=INK2, fontsize=8)
    ax.set(xlim=lim, ylim=lim, xlabel="SI-SDR vs interferer [dB]", ylabel="SI-SDR vs target [dB]",
           title="Which talker came out?")
    ax.legend(loc="upper right")
    _save(fig, out / "target_vs_interferer.png")

    # 4. accuracy / SI-SDR along the trial (window index) and vs enrollment-embedding quality
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    widx = np.array([r["win_idx"] for r in rows])
    ks = np.unique(widx)
    ax[0].plot(ks * win_s, [100 * np.mean([r["correct"] for r in rows if r["win_idx"] == k]) for k in ks],
               color=LEFT, marker="o", ms=4, label="accuracy [%]")
    ax0b = ax[0]
    ax0b.set(xlabel="window start in stimulus [s]", ylabel="accuracy [%]", ylim=(0, 100),
             title="Accuracy along the stimulus")
    ax0b.axhline(50, color=GRAY, lw=1, ls="--")
    d = np.array([r["emb_cos_target"] - r["emb_cos_interf"] for r in rows])
    mg = np.array([r["margin"] for r in rows])
    ax[1].scatter(d, mg, s=10, alpha=0.6, color=LEFT, edgecolors="none")
    ax[1].axhline(0, color=GRAY, lw=1)
    ax[1].set(xlabel="cos(e_ts, target) - cos(e_ts, interferer)",
              ylabel="SI-SDR(target) - SI-SDR(interferer) [dB]",
              title="Does a more distinctive embedding help?")
    _save(fig, out / "accuracy_vs_position_and_embedding.png")

    # 5. stitched streams: the target talker alternates every window
    st = np.load(C.OUT_DIR / tag / "streams.npz", allow_pickle=True)
    win = int(st["win"])
    if bool(st["contiguous"]):
        by_stream = {}
        for r in load_rows(tag):
            by_stream.setdefault(r["stream"], []).append(r)
        for j, name in enumerate(st["names"][:3]):
            est, ref, mix, side = st["est"][j], st["ref"][j], st["mix"][j], st["side"][j]
            T = min(len(est), int(20 * C.SR))           # first 20 s for readability
            vmax = spec_db(mix[:T]).max()
            fig, ax = plt.subplots(4, 1, figsize=(14, 9), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1, 2, 2, 2]))
            for w0 in range(0, T, win):
                s = side[w0]
                ax[0].axvspan(w0 / C.SR, min(w0 + win, T) / C.SR, color=SIDE_COLOR[C.SIDES[s]], alpha=0.85, lw=0)
                ax[0].text((w0 + win / 2) / C.SR, 0.5, "L" if s == 0 else "R", ha="center", va="center",
                           color="white", fontsize=8, fontweight="bold")
            rr = [r for r in by_stream.get(name, []) if r["start_s"] * C.SR < T]
            ax[0].set_title(f"{name}: target talker per {win_s:g} s window (blue L / orange R)", loc="left")
            ax[0].set_yticks([]), ax[0].grid(False)
            _show_spec(ax[1], mix[:T], vmax, "mixture (left + right)")
            _show_spec(ax[2], ref[:T], vmax, "reference: scheduled target")
            _show_spec(ax[3], est[:T], vmax, "DiffSpEx output (windows stitched)")
            for r in rr:
                c = GOOD if r["correct"] else BAD
                ax[3].text(r["start_s"] + win_s / 2, C.SR / 2000 * 0.92, f"{r['si_sdr']:.0f} dB",
                           ha="center", fontsize=7, color="white",
                           bbox=dict(boxstyle="round,pad=0.15", fc=c, ec="none"))
            ax[3].set_xlabel("time [s]   (tag on each window: SI-SDR; green = target picked, red = wrong talker)")
            _save(fig, out / f"stream_{name}.png")

        # 6. example windows, best / median / worst (paper Fig. 4)
        cand = [(r, i) for i, r in enumerate(load_rows(tag)) if r["valid"] and r["stream"] in set(st["names"])]
        if cand:
            cand.sort(key=lambda x: x[0]["si_sdr"])
            pick = [cand[-1], cand[len(cand) // 2], cand[0]]
            fig, ax = plt.subplots(3, 3, figsize=(12, 8))
            names = list(st["names"])
            for c, (r, _) in enumerate(pick):
                j = names.index(r["stream"])
                a0 = int(round(r["start_s"] * C.SR))
                segs = [st["mix"][j][a0:a0 + win], st["ref"][j][a0:a0 + win], st["est"][j][a0:a0 + win]]
                vmax = spec_db(segs[0]).max()
                for rr_, (x, lab) in enumerate(zip(segs, ["mixture", "ground truth", "prediction"])):
                    _show_spec(ax[rr_, c], x, vmax, (f"{r['si_sdr']:.1f} dB SI-SDR, target {r['side']}\n"
                                                    if rr_ == 0 else "") + lab)
            _save(fig, out / "example_windows.png")
    print(f"figures in {out}")


# ============================================================== compare evaluations
def plot_compare(tags):
    S = [json.loads((C.OUT_DIR / t / "summary.json").read_text()) for t in tags]
    labels = [f"{s['win_s']:g} s\n{s['schedule']}\n{s['enroll']}, N={s['n_steps']}" for s in S]
    x = np.arange(len(S))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(x, [100 * s["overall"]["acc"] for s in S], color=INK2, marker="o", label="all")
    for side in ("left", "right"):
        ax[0].plot(x, [100 * s["by_side"].get(side, {}).get("acc", np.nan) for s in S],
                   color=SIDE_COLOR[side], marker="o", label=f"target {side}")
    ax[0].plot(x, [100 * s["overall"]["mix_acc"] for s in S], color=GRAY, ls="--", label="mixture baseline")
    ax[0].set(ylim=(0, 100), ylabel="%", title="Accuracy (target picked)")
    ax[0].legend()
    ax[1].plot(x, [s["overall"]["si_sdr"] for s in S], color=LEFT, marker="o", label="SI-SDR")
    ax[1].plot(x, [s["overall"]["si_sdr_i"] for s in S], color=THIRD, marker="o", label="SI-SDRi")
    ax[1].plot(x, [s["streams"]["si_sdr"] for s in S], color=RIGHT, marker="o", label="stitched stream SI-SDR")
    ax[1].axhline(0, color=GRAY, lw=1)
    ax[1].set(ylabel="dB", title="Signal reconstruction")
    ax[1].legend()
    ax[2].plot(x, [s["overall"]["pesq"] for s in S], color=LEFT, marker="o", label="PESQ (NB)")
    ax[2].plot(x, [4.5 * s["overall"]["stoi"] for s in S], color=RIGHT, marker="o", label="STOI x 4.5")
    ax[2].set(title="Quality / intelligibility")
    ax[2].legend()
    for a in ax:
        a.set_xticks(x), a.set_xticklabels(labels, fontsize=8)
    _save(fig, C.OUT_DIR / "figs" / "compare.png")
    print(f"{'tag':40s} {'acc%':>6s} {'SI-SDR':>7s} {'SI-SDRi':>8s} {'PESQ':>5s} {'STOI':>5s}")
    for t, s in zip(tags, S):
        o = s["overall"]
        print(f"{t:40s} {100 * o['acc']:6.1f} {o['si_sdr']:7.2f} {o['si_sdr_i']:8.2f} {o['pesq']:5.2f} {o['stoi']:5.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", nargs="?", const=str(C.CKPT_DIR / "history.json"), default=None)
    p.add_argument("--eval", nargs="*", default=[])
    p.add_argument("--compare", nargs="*", default=[])
    a = p.parse_args()
    if a.history:
        plot_history(a.history)
    for t in a.eval:
        plot_eval(t)
    if a.compare:
        plot_compare(a.compare)
    if not (a.history or a.eval or a.compare):
        p.print_help()


if __name__ == "__main__":
    main()
