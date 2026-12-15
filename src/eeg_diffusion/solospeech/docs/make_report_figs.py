"""Figures for report.tex from the saved histories and eval_splits outputs (no GPU).

    python -m src.eeg_diffusion.solospeech.docs.make_report_figs
Writes docs/figs/{training_curves, train_vs_val, latency}.png and copies the visualize.py figures of `proposed`.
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
OUT = Path(__file__).parent / "figs"
RUNS = [("proposed", "proposed (e + ear + hazard)", "#257de0"), ("eeg_e_ear", "e + ear", "#00b894"),
        ("eeg_e", "e only", "#6a4ce2"), ("noeeg", "no EEG", "#666666")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25})


def training_curves():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for run, name, col in RUNS:
        d = pd.read_csv(CK / run / "training_history.csv")
        e = d.dropna(subset=["val_sisdr"])
        axs[0].plot(e.epoch, e.val_sisdr, color=col, lw=1.8, label=name)
        axs[1].plot(e.epoch, 100 * e.val_select, color=col, lw=1.8)
        axs[2].plot(d.epoch, d.val_loss, color=col, lw=1.8)
    axs[0].axhline(9.5, color="k", ls=":", lw=1)
    axs[0].text(2, 9.0, "DAC 12-codebook ceiling ≈ 9.5 dB", fontsize=8, va="top")
    axs[0].set(title="Validation SI-SDR (96 windows, 20 DDIM steps)", xlabel="epoch", ylabel="dB")
    axs[1].axhline(50, color="k", ls=":", lw=1)
    axs[1].set(title="Correct talker (%)", xlabel="epoch", ylabel="%", ylim=(30, 102))
    axs[2].set(title="Validation velocity loss (256 windows)", xlabel="epoch", ylabel="MSE", ylim=(0.54, 0.62))
    axs[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=160)
    plt.close(fig)


def train_vs_val():
    s = json.loads((RES / "eval_splits/summary.json").read_text())
    runs = [r for r in RUNS if f"{r[0]}/train" in s]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    y = np.arange(len(runs))[::-1]
    for ax, key, lab, ref in ((axs[0], "si_sdr", "SI-SDR (dB)", None), (axs[1], "correct", "correct talker (%)", 50)):
        k = 100 if key == "correct" else 1
        for yi, (run, name, col) in zip(y, runs):
            tr, va = k * s[f"{run}/train"][key], k * s[f"{run}/val"][key]
            ax.plot([va, tr], [yi, yi], color="#c8c8c8", lw=3, zorder=1)
            ax.scatter([tr], [yi], s=60, color=col, zorder=3, edgecolor="white", linewidth=2)
            ax.scatter([va], [yi], s=60, facecolor="white", edgecolor=col, linewidth=2, zorder=3)
            ax.text(tr, yi + 0.22, f"{tr:.1f}", ha="center", fontsize=8)
            ax.text(va, yi - 0.36, f"{va:.1f}", ha="center", fontsize=8)
        if ref:
            ax.axvline(ref, color="k", ls=":", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([r[1] for r in runs])
        ax.set_xlabel(lab)
        ax.set_ylim(-0.7, len(runs) - 0.3)
    axs[0].set_title("Filled = train windows, open = validation windows (256 each)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "train_vs_val.png", dpi=160)
    plt.close(fig)


def latency():
    lat = json.loads((RES / "eval_splits/latency.json").read_text())
    st = sorted(int(k.split("_")[1]) for k in lat if k.startswith("steps_"))
    parts = [("dac_encode", "DAC encode", "#666666"), ("cond_and_sampling", "conditioner + uDiT sampling", "#257de0"),
             ("dac_decode", "RVQ + DAC decode", "#00b894")]
    fig, ax = plt.subplots(figsize=(7, 3))
    left = np.zeros(len(st))
    for k, name, col in parts:
        v = np.array([lat[f"steps_{s}"][k] for s in st])
        ax.barh(range(len(st)), v, left=left, color=col, label=name, height=0.6, edgecolor="white", linewidth=2)
        left += v
    for i, s in enumerate(st):
        ax.text(left[i] + 20, i, f"{left[i]:.0f} ms  (RTF {lat[f'steps_{s}']['rtf']:.2f})", va="center", fontsize=8)
    ax.set_yticks(range(len(st)))
    ax.set_yticklabels([f"{s} step" + ("s" if s > 1 else "") for s in st])
    ax.set_xlabel("compute time per 4 s window, batch 1, RTX 3090 (ms)")
    ax.set_xlim(0, left.max() * 1.35)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "latency.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    training_curves()
    train_vs_val()
    latency()
    for p in (RES / "figs/proposed").glob("*.png"):
        shutil.copy(p, OUT / p.name)
    print(sorted(p.name for p in OUT.glob("*.png")))
