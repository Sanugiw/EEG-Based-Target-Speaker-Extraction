"""Detailed block diagram of switch_tse version 2 -> Docs/switch_tse_v2_block_diagram_detailed.png.

    python src/switch_tse/report/diagram_v2_detailed.py

Same style as diagram_v2_status.py (green = done, red = in progress), with the internals of every block.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PAL = {"done": ("#dcefdc", "#2e8b57"), "prog": ("#fbd9c8", "#d9583b"), "inp": ("#e6edfa", "#5b7aa8"),
       "dark": ("#3b2f63", "#3b2f63")}
INK, QUIET, ARROW, PURP, BROWN = "#1f2937", "#5b6470", "#3f4a5e", "#6b4fa0", "#b0702a"

fig, ax = plt.subplots(figsize=(27, 13.5), dpi=170)
ax.set_xlim(0, 44)
ax.set_ylim(0, 20.6)
ax.axis("off")


def box(x0, x1, y0, y1, title, lines, kind):
    fc, ec = PAL[kind]
    tc, lc = ("white", "#e5e0f3") if kind == "dark" else (INK, INK)
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.2", fc=fc, ec=ec, lw=1.5))
    cx, top = (x0 + x1) / 2, y1 - 0.62
    ax.text(cx, top, title, ha="center", va="center", fontsize=13.5, fontweight="bold", color=tc)
    for i, ln in enumerate(lines):
        ax.text(cx, top - 0.62 - 0.52 * i, ln, ha="center", va="center", fontsize=10.8, color=lc)


def frame(x0, x1, y0, y1, label, color):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.3", fc="none", ec=color,
                                lw=1.4, ls=(0, (5, 4))))
    ax.text(x0 + 0.35, y1 - 0.42, label, ha="left", va="center", fontsize=15, fontweight="bold", color=color)


def arrow(pts, label=None, lpos=None, color=ARROW, dashed=False, ha="center"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=1.5, ls=(0, (4, 3)) if dashed else "-", solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=13))
    if label:
        ax.text(*lpos, label, fontsize=11, color=color if color != ARROW else QUIET, ha=ha, va="center",
                bbox=dict(fc="white", ec="none", pad=1.2))


frame(0.5, 39.3, 10.2, 19.0, "EEG SIDE: who is attended, and when does it change? (switching module)", "#c07a2c")
frame(0.5, 39.3, 1.5, 8.9, "AUDIO SIDE: extract the attended talker (generation)", "#2f5f9e")

# ---------------- top lane (y 13.4 .. 17.6)
T0, T1 = 14.0, 17.2
box(1.0, 4.4, T0, T1, "EEG", ["62 channels", "128 Hz"], "inp")
box(5.3, 11.1, T0, T1, "EEG encoder (NODE_V2)", ["frozen copy, causal", "conv + GRU → e(t)", "64-d at 64 Hz", "hazard head → h(t)"], "done")
box(12.5, 18.3, T0, T1, "Matching margin", ["e(t) vs Mel features", "of ŝc and x − ŝc", "last 2 s → m(t)"], "prog")
box(19.7, 26.7, T0, T1, "Stay/switch filter (HSMM)", ["states: stay / other talker", "hazard: dwell age + h(t)", "evidence: β · m(t)", "→ P(other)"], "prog")
box(28.0, 32.2, T0, T1, "Commit rule", ["P(other) > θ:", "swap the talker", "refractory 2 s"], "prog")
box(33.6, 38.6, T0, T1, "Talker memory", ["3 s of DAC latents", "stay: ŝc", "switch: x − ŝc", "start: random talker"], "done")
box(28.0, 33.0, 10.85, 12.45, "Feedback encoder", ["DAC, last 3 s of ŝc and x − ŝc"], "done")

# ---------------- bottom lane (y 2.6 .. 7.4)
B0, B1 = 4.3, 7.4
box(1.0, 4.2, B0, B1, "Mixture x", ["mono, 16 kHz", "4 s window"], "inp")
box(5.1, 9.7, B0, B1, "DAC encoder", ["frozen codec", "1024-d at 50 Hz", "standardised → z_mix"], "done")
box(10.6, 14.2, B0, B1, "Flow start", ["x0 = z_mix", "+ 0.5 · noise"], "done")
box(15.1, 22.7, B0, B1, "Conditional generator", ["94 M DiT, block-causal", "adaLN from t and memory c", "flow matching, 8 Euler steps", "guidance: 2 passes per step"], "done")
box(23.6, 26.8, B0, B1, "DAC decoder", ["frozen", "→ ŝ, 16 kHz"], "done")
box(27.7, 32.5, B0, B1, "Learned refiner", ["STFT of x, ŝ, x − ŝ + phase", "10 dilated conv blocks", "FiLM from c", "→ complex mask on x"], "done")
box(33.4, 37.8, B0, B1, "Confidence gate", ["w = max(0, 1 − 2P)^γ", "out = (1 − w)·x + w·ŝc"], "done")
box(40.3, 43.9, 4.85, 6.85, "Attended talker", ["16 kHz"], "dark")

# ---------------- arrows, top lane
arrow([(4.4, 15.6), (5.3, 15.6)])
arrow([(11.1, 15.6), (12.5, 15.6)], "e(t)", (11.8, 16.0))
arrow([(18.3, 15.6), (19.7, 15.6)], "m(t)", (19.0, 16.0))
arrow([(26.7, 15.6), (28.0, 15.6)], "P", (27.35, 16.0))
arrow([(32.2, 15.6), (33.6, 15.6)], "swap", (32.9, 16.0))
arrow([(8.2, T1), (8.2, 17.9), (23.2, 17.9), (23.2, T1)], "h(t)", (15.7, 17.9))
arrow([(30.0, 12.7), (30.0, 13.1), (30.0, T0)], None) if False else None
arrow([(28.0, 11.65), (15.6, 11.65), (15.6, T0)], "Mel of ŝc and x − ŝc", (21.5, 11.65))
arrow([(33.0, 11.65), (35.2, 11.65), (35.2, T0)], "z", (34.1, 11.9))

# ---------------- arrows, bottom lane
arrow([(4.2, 5.85), (5.1, 5.85)])
arrow([(9.7, 5.85), (10.6, 5.85)])
arrow([(14.2, 5.85), (15.1, 5.85)])
arrow([(22.7, 5.85), (23.6, 5.85)], "ẑ", (23.15, 6.25))
arrow([(26.8, 5.85), (27.7, 5.85)], "ŝ", (27.25, 6.25))
arrow([(32.5, 5.85), (33.4, 5.85)], "ŝ'", (32.95, 6.25))
arrow([(37.8, 5.85), (40.3, 5.85)], None)
arrow([(4.2, 5.0), (4.65, 5.0), (4.65, 3.4), (29.6, 3.4), (29.6, B0)], "x (mixture)", (11.0, 3.4))
arrow([(37.8, 4.0), (38.6, 4.0), (38.6, 2.1), (40.0, 2.1)] if False else [(37.8, 4.0), (38.3, 4.0)]) if False else None

# memory c to generator and refiner (brown); P to gate (purple); causal feedback (dashed purple)
arrow([(36.4, T0), (36.4, 8.2), (19.0, 8.2), (19.0, B1)], "memory → attentive pooling → c", (25.0, 8.2), color=BROWN)
arrow([(30.0, 8.2), (30.0, B1)], None, color=BROWN)
arrow([(25.0, T0), (25.0, 9.6), (35.6, 9.6), (35.6, B1)], "P(other) → weight w", (28.0, 9.6), color=PURP)
arrow([(31.4, B1), (31.4, 10.85)], None, color=PURP, dashed=True)
ax.text(31.7, 9.25, "ŝc: causal feedback", fontsize=10.5, color=PURP, ha="left", va="center")

ax.text(1.0, 2.1, "Closed loop in 1 s blocks over the last 4 s window (50 ms cross-fade). The memory starts as a random talker; "
        "after a commit, memory refresh pauses for 2 s.", fontsize=11.5, color=QUIET, va="center")

# legend
for i, (k, txt) in enumerate((("done", "Done"), ("prog", "In progress"), ("inp", "Input"))):
    fc, ec = PAL[k]
    x = 1.0 + i * 5.2
    ax.add_patch(FancyBboxPatch((x, 19.8), 0.8, 0.5, boxstyle="round,pad=0,rounding_size=0.1", fc=fc, ec=ec, lw=1.6))
    ax.text(x + 1.0, 20.05, txt, fontsize=13, color=INK, va="center")

OUT = pathlib.Path(__file__).resolve().parents[3] / "Docs" / "switch_tse_v2_block_diagram_detailed.png"
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
