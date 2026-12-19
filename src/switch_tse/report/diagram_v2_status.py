"""Block diagram of switch_tse version 2 in the NODE_V2 encoder-diagram colour style -> Docs/switch_tse_v2_block_diagram_status.png (green = done, red = in progress).

    python src/switch_tse/report/diagram_v2_status.py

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
       "dark": ("#3b2f63", "#3b2f63"),
       "done": ("#dcefdc", "#2e8b57"), "prog": ("#fbd9c8", "#d9583b")}
GREY_F, GREY_E = PAL["grey"]
BLUE_F, BLUE_E = PAL["blue"]
DARK_F = PAL["dark"][0]
INK, QUIET = "#1f2937", "#5b6470"
ARROW = "#3f4a5e"
PURP = "#6b4fa0"

fig, ax = plt.subplots(figsize=(17.5, 7.6), dpi=200)
ax.set_xlim(0, 28)
ax.set_ylim(0.2, 10.7)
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


def pill(cx, y, kind, w=1.5):
    done = kind == "done"
    c = "#2e8b57" if done else "#d9583b"
    ax.add_patch(FancyBboxPatch((cx - w / 2, y), w, 0.42, boxstyle="round,pad=0,rounding_size=0.2", fc=c, ec=c))
    ax.text(cx, y + 0.22, "DONE" if done else "IN PROGRESS", ha="center", va="center", fontsize=11 if done else 10,
            fontweight="bold", color="white")


# ---- frames
frame(3.4, 0.4, 22.2, 10.4, "TSE MODULE WITH SWITCHING", "#5b7aa8")
frame(3.7, 5.1, 21.9, 9.7, "SWITCHING MODULE (slow): which talker, when", "#c07a2c", lw=1.3)
ax.text(4.6, 0.68, "GENERATION (fast): extract the attended talker", fontsize=13.5, fontweight="bold", color="#2f5f9e", va="center")

# ---- inputs from the rest of the system (left)
box(0.15, 6.2, 3.1, 8.6, "EEG encoder", ["NODE_V2"], "done", fs=13)
box(0.15, 1.7, 3.1, 3.5, "Audio encoder", ["DAC"], "done", fs=13)

# ---- switching module (top row)
box(4.0, 6.2, 7.9, 8.6, "Matching margin", ["match e(t) to speech"], "prog")
box(8.6, 6.2, 12.5, 8.6, "Stay/switch filter", ["P(other)"], "prog")
box(13.2, 6.2, 17.1, 8.6, "Talker memory", ["3 s DAC latents"], "done")
box(17.8, 6.2, 21.7, 8.6, "Feedback encoder", ["DAC"], "done")

# ---- generator path (bottom row)
box(4.6, 1.5, 9.4, 4.1, "Conditional generator", ["flow matching, 8 steps"], "done")
box(10.0, 1.5, 11.9, 4.1, "Decoder", ["DAC"], "done")
box(12.5, 1.5, 16.9, 4.1, "Learned refiner", ["STFT mask"], "done")
box(17.5, 1.5, 21.2, 4.1, "Confidence gate", [r"w from $P_{other}$"], "done")
ax.add_patch(FancyBboxPatch((22.45, 1.3), 3.1, 4.2, boxstyle="round,pad=0,rounding_size=0.25", fc="#f6f2fb", ec=PURP, lw=1.8))
ax.text(24.0, 5.1, "OUTPUT", ha="center", va="center", fontsize=14, fontweight="bold", color=PURP)
box(22.75, 2.0, 25.25, 3.6, "Attended talker", ["16 kHz"], "dark", fs=11.5)

# ---- arrows: inputs
arrow([(3.1, 7.4), (4.0, 7.4)], "e(t)", (3.55, 7.68))
arrow([(3.1, 6.5), (3.55, 6.5), (3.55, 5.4), (9.0, 5.4), (9.0, 6.2)], "h(t)", (8.0, 5.4))
arrow([(3.1, 2.6), (4.6, 2.6)], "latents", (3.85, 2.85))

# ---- arrows: switching module
arrow([(7.9, 7.4), (8.6, 7.4)], "m(t)", (8.25, 7.68))
arrow([(12.5, 7.4), (13.2, 7.4)], "P", (12.85, 7.68))
arrow([(17.8, 7.4), (17.1, 7.4)], "z", (17.45, 7.68))
arrow([(19.75, 8.6), (19.75, 9.05), (5.95, 9.05), (5.95, 8.6)], "ŝc and x − ŝc (Mel)", (16.2, 9.28))

# ---- arrows: memory to generator and refiner, gate weight from the filter
arrow([(14.0, 6.2), (14.0, 4.75), (7.0, 4.75), (7.0, 4.1)], "memory", (9.7, 4.93))
arrow([(15.2, 6.2), (15.2, 4.1)], "memory", (15.32, 5.35), ha="left")
arrow([(11.6, 6.2), (11.6, 4.4), (19.35, 4.4), (19.35, 4.1)], r"w(t) from P$_{other}$", (17.9, 4.6))

# ---- generator path
for a, b in (((9.4, 2.8), (10.0, 2.8)), ((11.9, 2.8), (12.5, 2.8)), ((16.9, 2.8), (17.5, 2.8)),
             ((21.2, 2.8), (22.75, 2.8))):
    arrow([a, b])

# ---- causal feedback (dashed)
arrow([(24.0, 5.5), (24.0, 7.4), (21.7, 7.4)], None, color=PURP, dashed=True)
ax.text(24.2, 6.5, "ŝc (refiner output):\ncausal feedback", fontsize=11, color=QUIET, ha="left", va="center")

# ---- legend (inside the picture, top right)
for y, (fc, ec), txt in ((9.7, PAL["done"], "Done"), (9.0, PAL["prog"], "In progress")):
    ax.add_patch(FancyBboxPatch((22.7, y - 0.22), 0.7, 0.44, boxstyle="round,pad=0,rounding_size=0.1", fc=fc, ec=ec, lw=1.6))
    ax.text(23.65, y, txt, fontsize=13, color=INK, va="center")

OUT = pathlib.Path(__file__).resolve().parents[3] / "Docs" / "switch_tse_v2_block_diagram_status.png"
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
