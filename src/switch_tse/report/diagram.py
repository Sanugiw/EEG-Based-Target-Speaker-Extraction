"""Block diagram of the TSE module with the switching module inside (PNG for the report; run by make_report.py)."""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

GREY_F, GREY_E = "#eef0f3", "#9aa1ab"
BLUE_F, BLUE_E = "#dbe8fd", "#2563eb"
DARK_F = "#1f2937"
INK, QUIET = "#1f2937", "#5b6470"
ARROW = "#6b7280"

fig, ax = plt.subplots(figsize=(13, 6.3), dpi=200)
ax.set_xlim(0, 21.5)
ax.set_ylim(0, 10.4)
ax.axis("off")


def box(x0, y0, x1, y1, title, lines=(), kind="grey"):
    fc, ec, tc, lc = {"grey": (GREY_F, GREY_E, INK, QUIET), "blue": (BLUE_F, BLUE_E, INK, INK),
                      "dark": (DARK_F, DARK_F, "white", "#d1d5db")}[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=fc, ec=ec, lw=1.6 if kind == "blue" else 1.1))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    n = len(lines)
    top_y = cy + 0.24 * n
    ax.text(cx, top_y, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc)
    for i, ln in enumerate(lines):
        ax.text(cx, top_y - 0.42 * (i + 1), ln, ha="center", va="center", fontsize=8.6, color=lc)


def frame(x0, y0, x1, y1, label, color, lw=1.2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="none", ec=color, lw=lw, ls=(0, (5, 4))))
    ax.text(x0 + 0.25, y1 - 0.32, label, ha="left", va="center", fontsize=11.5, fontweight="bold", color=INK)


def arrow(points, label=None, lpos=None, color=ARROW, ha="center"):
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=1.2, solid_capstyle="round")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11))
    if label:
        ax.text(*lpos, label, fontsize=8.6, color=QUIET, ha=ha, va="center")


# ---- frames
frame(3.3, 0.7, 18.55, 9.9, "4  TSE module with switching", GREY_E)
frame(3.6, 5.0, 18.3, 9.05, "Switching module", BLUE_E, lw=1.3)

# ---- inputs from the rest of the system (left)
box(0.15, 5.7, 2.85, 7.7, "EEG encoder (1)", ["NODE_V2", "e(t): 64-d, 64 Hz", "hazard h(t)"])
box(0.15, 3.0, 2.85, 4.3, "Fusion module (3)", ["F(t): not used"])
box(0.15, 1.2, 2.85, 2.5, "Audio encoder (2)", ["DAC encoder:", "mixture latents"])

# ---- switching module (top row)
box(3.9, 5.7, 6.8, 7.9, "Matching margin", ["NODE_V2 matcher:", "e(t) vs ŝ and x − ŝ,", "last 2 s, gives m(t)"])
box(7.5, 5.7, 10.5, 7.9, "Stay/switch filter", ["semi-Markov: dwell age,", "hazard h(t), margin m(t)", "gives π(t)"], "blue")
box(11.2, 5.7, 14.3, 7.9, "Talker memory", ["DAC latents of 3 s:", "stay: ŝ, switch: x − ŝ", "confidence (1 − 2π)₊"], "blue")
box(15.0, 5.7, 18.0, 7.9, "Feedback encoder", ["DAC encoder:", "last 3 s of ŝ", "and of x − ŝ"])

# ---- generator path (bottom row)
box(5.3, 1.4, 9.4, 3.6, "Conditional generator", ["flow matching on DAC latents", "memory read by pooling", "null condition: mixture"])
box(9.9, 1.4, 11.6, 3.6, "Decoder", ["DAC", "to audio"])
box(12.1, 1.4, 15.2, 3.6, "Learned refiner", ["complex mask on the", "mixture STFT, from ŝ,", "x − ŝ and the memory"], "blue")
box(15.7, 1.4, 18.3, 3.6, "Confidence gate", ["(1 − w) x + w ŝ", r"w = $(1 - 2\pi)_+^{\gamma}$"], "blue")
box(19.0, 1.6, 21.45, 3.4, "Attended talker", ["ŝ(t), 16 kHz"], "dark")

# ---- arrows: inputs
arrow([(2.85, 7.2), (3.9, 7.2)], "e(t)", (3.1, 7.45))
arrow([(2.85, 6.0), (3.35, 6.0), (3.35, 5.35), (9.0, 5.35), (9.0, 5.7)], "h(t)", (5.0, 5.55))
arrow([(2.85, 1.85), (5.3, 1.85)], "latents", (4.05, 2.07))

# ---- arrows: switching module
arrow([(6.8, 6.8), (7.5, 6.8)], "m(t)", (7.15, 7.05))
arrow([(10.5, 6.8), (11.2, 6.8)], "π(t)", (10.85, 7.05))
arrow([(15.0, 6.8), (14.3, 6.8)], "z", (14.65, 7.05))
arrow([(16.5, 7.9), (16.5, 8.35), (5.35, 8.35), (5.35, 7.9)], "ŝ and x − ŝ (Mel)", (10.9, 8.57))

# ---- arrows: memory to generator and refiner, confidence to the gate, generator path
arrow([(11.5, 5.7), (11.5, 4.6), (7.35, 4.6), (7.35, 3.6)], "memory", (9.4, 4.82))
arrow([(12.6, 5.7), (12.6, 3.6)], "memory", (12.72, 4.4), ha="left")
arrow([(14.0, 5.7), (14.0, 4.75), (17.0, 4.75), (17.0, 3.6)], "w(t)", (15.5, 4.52))
arrow([(9.4, 2.5), (9.9, 2.5)])
arrow([(11.6, 2.5), (12.1, 2.5)])
arrow([(15.2, 2.5), (15.7, 2.5)])
arrow([(18.3, 2.5), (19.1, 2.5)])

# ---- feedback loop
arrow([(20.2, 3.4), (20.2, 6.8), (18.0, 6.8)], "past output ŝ", (20.33, 5.1), ha="left")
ax.text(20.33, 4.7, "(causal feedback)", fontsize=8.6, color=QUIET, ha="left", va="center")

# ---- legend
for i, (fc, ec, txt) in enumerate([(GREY_F, GREY_E, "existing or planned in the system"),
                                   (BLUE_F, BLUE_E, "new parts"),
                                   (DARK_F, DARK_F, "output")]):
    x = 3.4 + i * 5.2
    ax.add_patch(FancyBboxPatch((x, 0.12), 0.45, 0.3, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=1.1))
    ax.text(x + 0.6, 0.27, txt, fontsize=9.5, color=INK, va="center")

import pathlib
OUT = pathlib.Path(__file__).resolve().parents[3] / "results" / "switch_tse" / "report" / "diagram.png"
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
