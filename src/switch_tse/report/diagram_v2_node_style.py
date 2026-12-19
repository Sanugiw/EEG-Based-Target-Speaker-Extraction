"""Block diagram of switch_tse version 2 in the NODE_V2 encoder-diagram colour style -> Docs/switch_tse_v2_block_diagram_node_style.png.

    ~/.venvs/docs/bin/python src/switch_tse/report/diagram_v2_node_style.py

Same style as diagram.py (which draws the version-1 design for the report), updated to what the code does now:
frozen NODE_V2 copy, DAC-only talker memory read by a learned pooling, 94 M flow-matching generator (8 Euler steps),
learned refiner conditioned on the pooled memory, gate weight from the filter's P(other).
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PAL = {"blue": ("#dce8fa", "#5b7aa8"), "green": ("#dcefdc", "#5b9a68"), "purple": ("#e9e1f6", "#7a5fb0"),
       "pink": ("#fbdde0", "#c0566a"), "peach": ("#fde9d0", "#d08a3a"), "grey": ("#eef0f6", "#9aa1b5"),
       "dark": ("#3b2f63", "#3b2f63")}
GREY_F, GREY_E = PAL["grey"]
BLUE_F, BLUE_E = PAL["blue"]
DARK_F = PAL["dark"][0]
INK, QUIET = "#1f2937", "#5b6470"
ARROW = "#3f4a5e"
PURP = "#6b4fa0"

fig, ax = plt.subplots(figsize=(17.5, 7.6), dpi=200)
ax.set_xlim(0, 28)
ax.set_ylim(0.7, 10.7)
ax.axis("off")


def box(x0, y0, x1, y1, title, lines=(), kind="grey", fs=13.5):
    fc, ec = PAL[kind]
    tc, lc = ("white", "#e5e0f3") if kind == "dark" else (INK, INK)
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=fc, ec=ec, lw=1.3))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    n = len(lines)
    top_y = cy + 0.27 * n
    ax.text(cx, top_y, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
    for i, ln in enumerate(lines):
        ax.text(cx, top_y - 0.55 * (i + 1), ln, ha="center", va="center", fontsize=11.5, color=lc)


def frame(x0, y0, x1, y1, label, color, lw=1.2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="none", ec=color, lw=lw, ls=(0, (5, 4))))
    ax.text(x0 + 0.25, y1 - 0.34, label, ha="left", va="center", fontsize=14, fontweight="bold", color=color)


def arrow(points, label=None, lpos=None, color=ARROW, ha="center", dashed=False):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=1.2, solid_capstyle="round", ls=(0, (4, 3)) if dashed else "-")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11))
    if label:
        ax.text(*lpos, label, fontsize=11, color=QUIET, ha=ha, va="center",
                bbox=dict(fc="white", ec="none", pad=1.2))


# ---- frames
frame(3.4, 1.0, 22.2, 10.4, "TSE MODULE WITH SWITCHING", "#5b7aa8")
frame(3.7, 5.5, 21.9, 9.7, "SWITCHING MODULE (slow): which talker, when", "#c07a2c", lw=1.3)
ax.text(4.6, 1.22, "GENERATION (fast): extract the attended talker", fontsize=13.5, fontweight="bold", color="#2f5f9e", va="center")

# ---- inputs from the rest of the system (left)
box(0.15, 6.2, 3.1, 8.6, "EEG encoder", ["NODE_V2"], "blue", fs=13)
box(0.15, 4.1, 3.1, 5.3, "Fusion module", [], "grey", fs=13)
box(0.15, 1.7, 3.1, 3.5, "Audio encoder", ["DAC"], "blue", fs=13)

for (bx, by) in ((1.3, 5.62), (1.3, 1.12)):      # tick on the encoders that are already done
    ax.add_patch(FancyBboxPatch((bx, by), 0.6, 0.5, boxstyle="round,pad=0,rounding_size=0.12", fc="#5b9a68", ec="#5b9a68"))
    ax.text(bx + 0.3, by + 0.26, "✓", ha="center", va="center", fontsize=14, fontweight="bold", color="white")

# ---- switching module (top row)
box(4.0, 6.2, 7.9, 8.6, "Matching margin", ["match e(t) to speech"], "green")
box(8.6, 6.2, 12.5, 8.6, "Stay/switch filter", ["P(other)"], "purple")
box(13.2, 6.2, 17.1, 8.6, "Talker memory", ["3 s DAC latents"], "peach")
box(17.8, 6.2, 21.7, 8.6, "Feedback encoder", ["DAC"], "blue")

# ---- generator path (bottom row)
box(4.6, 1.5, 9.4, 4.1, "Conditional generator", ["flow matching, 8 steps"], "blue")
box(10.0, 1.5, 11.9, 4.1, "Decoder", ["DAC"], "grey")
box(12.5, 1.5, 16.9, 4.1, "Learned refiner", ["STFT mask"], "pink")
box(17.5, 1.5, 21.2, 4.1, "Confidence gate", [r"w from $P_{other}$"], "purple")
ax.add_patch(FancyBboxPatch((22.45, 1.3), 3.1, 4.2, boxstyle="round,pad=0,rounding_size=0.25", fc="#f6f2fb", ec=PURP, lw=1.8))
ax.text(24.0, 5.1, "OUTPUT", ha="center", va="center", fontsize=14, fontweight="bold", color=PURP)
box(22.75, 2.0, 25.25, 3.6, "Attended talker", ["16 kHz"], "dark", fs=11.5)

# ---- arrows: inputs
arrow([(3.1, 7.4), (4.0, 7.4)], "e(t)", (3.55, 7.68))
arrow([(3.1, 6.5), (3.55, 6.5), (3.55, 5.8), (10.55, 5.8), (10.55, 6.2)], "h(t)", (6.5, 5.97))
arrow([(3.1, 2.6), (4.6, 2.6)], "latents", (3.85, 2.85))

# ---- arrows: switching module
arrow([(7.9, 7.4), (8.6, 7.4)], "m(t)", (8.25, 7.68))
arrow([(12.5, 7.4), (13.2, 7.4)], "P", (12.85, 7.68))
arrow([(17.8, 7.4), (17.1, 7.4)], "z", (17.45, 7.68))
arrow([(19.75, 8.6), (19.75, 9.05), (5.95, 9.05), (5.95, 8.6)], "ŝc and x − ŝc (Mel)", (16.2, 9.28))

# ---- arrows: memory to generator and refiner, gate weight from the filter
arrow([(14.0, 6.2), (14.0, 5.1), (7.0, 5.1), (7.0, 4.1)], "memory", (9.7, 5.32))
arrow([(15.2, 6.2), (15.2, 4.1)], "memory", (15.32, 4.75), ha="left")
arrow([(11.6, 6.2), (11.6, 4.55), (19.35, 4.55), (19.35, 4.1)], r"w(t) from P$_{other}$", (17.9, 4.32))

# ---- generator path
for a, b in (((9.4, 2.8), (10.0, 2.8)), ((11.9, 2.8), (12.5, 2.8)), ((16.9, 2.8), (17.5, 2.8)),
             ((21.2, 2.8), (22.75, 2.8))):
    arrow([a, b])

# ---- causal feedback (dashed)
arrow([(24.0, 5.5), (24.0, 7.4), (21.7, 7.4)], None, color=PURP, dashed=True)
ax.text(24.2, 6.5, "ŝc (refiner output):\ncausal feedback", fontsize=11, color=QUIET, ha="left", va="center")

OUT = pathlib.Path(__file__).resolve().parents[3] / "Docs" / "switch_tse_v2_block_diagram_node_style.png"
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
