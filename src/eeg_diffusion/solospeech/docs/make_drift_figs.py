"""Figures for drift_report.tex (no GPU; run eval_splits, eval_tradeoff and visualize_drift first).

    python -m src.eeg_diffusion.solospeech.docs.make_drift_figs
Writes docs/figs/drift/{training, train_vs_val, cost_quality}.png and copies the visualize_drift figures.
"""
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
CK = ROOT / "checkpoints/eeg_diffusion/solospeech"
RES = ROOT / "results/eeg_diffusion/solospeech"
OUT = Path(__file__).parent / "figs/drift"
BLUE, ORANGE, GRAY, AQUA = "#257de0", "#f47230", "#666666", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25})


def quality():
    q0 = {r["steps"]: r for r in json.loads((RES / "eval_tradeoff/summary.json").read_text())["rows"]}
    qd = json.loads((RES / "eval_tradeoff_drift_proposed/summary.json").read_text())["rows"][0]
    return q0, qd


def training():
    d = pd.read_csv(CK / "drift_proposed/training_history.csv")
    e = d.dropna(subset=["val_sisdr"])
    q0, _ = quality()
    best = e.loc[e.val_sisdr.idxmax()]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axs[0]
    ax.plot([0] + list(e.epoch), [q0[1]["si_sdr"]] + list(e.val_sisdr), "o-", color=BLUE, ms=3, label="drift (1 step)")
    ax.axhline(q0[20]["si_sdr"], color=GRAY, ls="--", lw=1, label="proposed, DDIM-20 (−3.08)")
    ax.axhline(q0[1]["si_sdr"], color=AQUA, ls=":", lw=1.2, label="proposed, DDIM-1 = drift at init (−2.17)")
    ax.scatter([best.epoch], [best.val_sisdr], s=60, color=ORANGE, zorder=5, label=f"best epoch {int(best.epoch)}")
    ax.set(title="Validation SI-SDR (96 windows)", xlabel="epoch (0 = initialisation)", ylabel="dB")
    ax.legend(fontsize=7, frameon=False, loc="center right")
    ax = axs[1]
    ax.plot([0] + list(e.epoch), [100 * q0[1]["correct"]] + list(100 * e.val_select), "o-", color=BLUE, ms=3)
    ax.axhline(100 * q0[20]["correct"], color=GRAY, ls="--", lw=1)
    ax.axhline(50, color="k", ls=":", lw=1)
    ax.set(title="Correct talker (%)", xlabel="epoch", ylim=(40, 100))
    ax = axs[2]
    ax.plot(d.epoch, d.train_loss, color=BLUE, lw=1.8, label="train (drift loss)")
    ax.plot(d.epoch, d.val_loss, color=ORANGE, lw=1.8, label="validation (256 windows)")
    ax.set(title="Drifting loss ‖x̂ − sg(x̂ + V)‖²  = mean |V|²", xlabel="epoch")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "training.png", dpi=160)
    plt.close(fig)


def train_vs_val():
    s = json.loads((RES / "eval_splits/summary_drift_proposed_proposed.json").read_text())
    runs = [("drift_proposed", "drift (1 step)", BLUE), ("proposed", "proposed (DDIM-20)", GRAY)]
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.8))
    y = np.arange(len(runs))[::-1]
    for ax, key, lab in ((axs[0], "si_sdr", "SI-SDR (dB)"), (axs[1], "correct", "correct talker (%)"),
                         (axs[2], "si_sdr_correct", "SI-SDR on correct windows (dB)")):
        k = 100 if key == "correct" else 1
        for yi, (run, name, col) in zip(y, runs):
            tr, va = k * s[f"{run}/train"][key], k * s[f"{run}/val"][key]
            ax.plot([va, tr], [yi, yi], color="#c8c8c8", lw=3, zorder=1)
            ax.scatter([tr], [yi], s=60, color=col, zorder=3, edgecolor="white", linewidth=2)
            ax.scatter([va], [yi], s=60, facecolor="white", edgecolor=col, linewidth=2, zorder=3)
            ax.text(tr, yi + 0.22, f"{tr:.1f}", ha="center", fontsize=8)
            ax.text(va, yi - 0.36, f"{va:.1f}", ha="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([r[1] for r in runs] if key == "si_sdr" else [])
        ax.set_xlabel(lab)
        ax.set_ylim(-0.7, len(runs) - 0.3)
    axs[0].set_title("Filled = 256 train windows, open = 256 validation windows", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "train_vs_val.png", dpi=160)
    plt.close(fig)


def cost_quality():
    q0, qd = quality()
    lat0 = json.loads((RES / "eval_splits/latency.json").read_text())
    latd = json.loads((RES / "eval_splits/latency_drift_proposed.json").read_text())["steps_1"]
    rows = [("proposed, DDIM-20 (used)", lat0["steps_20"], q0[20], GRAY),
            ("proposed, DDIM-1", lat0["steps_1"], q0[1], AQUA),
            ("drift, 1 step", latd, qd, BLUE)]
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 4, figsize=(15, 2.9), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1]))
    ax = axs[0]
    for yi, (name, l, q, col) in zip(y, rows):
        left = 0
        for k, c in (("dac_encode", "#8c8c8c"), ("cond_and_sampling", col), ("dac_decode", "#1aa37a")):
            ax.barh(yi, l[k], left=left, color=c, height=0.6)
            left += l[k]
        ax.text(left + 20, yi, f"{l['total_ms']:.0f} ms (RTF {l['rtf']:.3f})", va="center", fontsize=8)
    ax.set_xlim(0, 1250)
    ax.set_xlabel("compute per 4 s window (ms)\n(grey encode · colour uDiT · green decode)")
    ax.set_title("Cost")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    for ax, (k, title, mixk) in zip(axs[1:], (("si_sdr", "SI-SDR (dB)", None), ("pesq", "PESQ (wb)", "pesq_mix"),
                                            ("stoi", "STOI", "stoi_mix"))):
        vals = [r[2][k] for r in rows]
        base = 0 if k == "si_sdr" else min(vals + [rows[0][2][mixk]]) - 0.05 * (1 if k == "pesq" else 1)
        ax.barh(y, [v - base for v in vals], left=base, color=[r[3] for r in rows], height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.2f} " if k != "stoi" else f" {v:.3f}", va="center", fontsize=8,
                    ha="right" if k == "si_sdr" else "left")
        if mixk:
            ax.axvline(rows[0][2][mixk], color="k", ls="--", lw=1)
            ax.text(rows[0][2][mixk], y[-1] - 0.55, " mixture", fontsize=7)
            ax.set_xlim(base, max(vals + [rows[0][2][mixk]]) + 0.04)
        else:
            ax.set_xlim(min(vals) * 1.3, 0.3)
        ax.set_title(title + " (higher = better)")
    fig.suptitle("Cost and quality on the same 96 validation windows", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "cost_quality.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    training()
    train_vs_val()
    cost_quality()
    for p in (RES / "figs/drift_proposed").glob("d*.png"):
        shutil.copy(p, OUT / p.name)
    print(sorted(p.name for p in OUT.glob("*.png")))
