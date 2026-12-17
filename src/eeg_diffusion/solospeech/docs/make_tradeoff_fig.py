"""Figure 3 of the report: compute time next to SI-SDR / PESQ / STOI for each DDIM step count (side by side).

    python -m src.eeg_diffusion.solospeech.docs.make_tradeoff_fig      # after eval_tradeoff and eval_splits --latency
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]
RES = ROOT / "results/eeg_diffusion/solospeech"


def main():
    q = {r["steps"]: r for r in json.loads((RES / "eval_tradeoff/summary.json").read_text())["rows"]}
    lat = json.loads((RES / "eval_splits/latency.json").read_text())
    steps = sorted(q)
    y = list(range(len(steps)))[::-1]
    lab = [f"{s} step{'s' if s > 1 else ''}" + (" (used)" if s == 20 else "") for s in steps]
    best = max(steps, key=lambda s: q[s]["si_sdr"])
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True, gridspec_kw=dict(width_ratios=[1.6, 1, 1, 1]))

    a = ax[0]
    for yi, s in zip(y, steps):
        l = lat[f"steps_{s}"]
        left = 0
        for k, c, name in (("dac_encode", "#6b6b6b", "DAC encode"), ("cond_and_sampling", "#2a7ab9", "uDiT sampling"),
                           ("dac_decode", "#1aa37a", "RVQ + DAC decode")):
            a.barh(yi, l[k], left=left, color=c, height=0.6, label=name if yi == y[0] else None)
            left += l[k]
        a.text(left + 30, yi, f"{l['total_ms']:.0f} ms (RTF {l['rtf']:.2f})", va="center", fontsize=8)
    a.set_xlim(0, 2700)
    a.set_xlabel("compute per 4 s window (ms)")
    a.set_title("Cost")
    a.legend(fontsize=7, loc="upper right")
    a.set_yticks(y)
    a.set_yticklabels(lab)

    for a, (k, title, fmt, mix) in zip(ax[1:], (("si_sdr", "SI-SDR (dB)", "{:.2f}", None),
                                                ("pesq", "PESQ (wb)", "{:.2f}", "pesq_mix"),
                                                ("stoi", "STOI", "{:.3f}", "stoi_mix"))):
        vals = [q[s][k] for s in steps]
        cols = ["#e08a2c" if s == best else "#9bbcd8" for s in steps]
        lo = min(vals + ([q[steps[0]][mix]] if mix else []))
        hi = max(vals + ([q[steps[0]][mix]] if mix else []))
        pad = (hi - lo) * 0.6 + 1e-3
        base = lo - pad if k != "si_sdr" else 0
        a.barh(y, [v - base for v in vals], left=base, color=cols, height=0.6)
        for yi, v in zip(y, vals):
            a.text(v, yi, " " + fmt.format(v), va="center", fontsize=8,
                   ha="left" if (k != "si_sdr" or v >= 0) else "right")
        if mix:
            a.axvline(q[steps[0]][mix], color="grey", ls="--", lw=1)
            a.text(q[steps[0]][mix], y[-1] - 0.5, " mixture", color="grey", fontsize=7)
        if k == "si_sdr":
            a.set_xlim(min(vals) * 1.25, 0.2)
        else:
            a.set_xlim(base, hi + pad * 0.8)
        a.set_title(title + ("  (higher = better)" if k == "si_sdr" else ""))
    fig.suptitle("SoloSpeech v1 (proposed, epoch 90): cost vs. quality per DDIM step count, 96 validation windows",
                 fontsize=10)
    fig.tight_layout()
    out = Path(__file__).with_name("figs") / "tradeoff.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
