"""Block diagram of switch_tse version 2 (the final system) -> Docs/switch_tse_v2_block_diagram.png.

    ~/.venvs/docs/bin/python src/switch_tse/report/diagram_v2.py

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

GREY_F, GREY_E = "#eef0f3", "#9aa1ab"
BLUE_F, BLUE_E = "#dbe8fd", "#2563eb"
DARK_F = "#1f2937"
INK, QUIET = "#1f2937", "#5b6470"
ARROW = "#6b7280"

fig, ax = plt.subplots(figsize=(17.5, 7.6), dpi=200)
ax.set_xlim(0, 28)
ax.set_ylim(-0.7, 10.7)
ax.axis("off")


def box(x0, y0, x1, y1, title, lines=(), kind="grey"):
    fc, ec, tc, lc = {"grey": (GREY_F, GREY_E, INK, QUIET), "blue": (BLUE_F, BLUE_E, INK, INK),
                      "dark": (DARK_F, DARK_F, "white", "#d1d5db")}[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=fc, ec=ec, lw=1.6 if kind == "blue" else 1.1))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    n = len(lines)
    top_y = cy + 0.22 * n
    ax.text(cx, top_y, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=tc)
    for i, ln in enumerate(lines):
        ax.text(cx, top_y - 0.44 * (i + 1), ln, ha="center", va="center", fontsize=8.8, color=lc)


def frame(x0, y0, x1, y1, label, color, lw=1.2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="none", ec=color, lw=lw, ls=(0, (5, 4))))
    ax.text(x0 + 0.25, y1 - 0.34, label, ha="left", va="center", fontsize=11.8, fontweight="bold", color=INK)


def arrow(points, label=None, lpos=None, color=ARROW, ha="center", dashed=False):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=1.2, solid_capstyle="round", ls=(0, (4, 3)) if dashed else "-")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=11))
    if label:
        ax.text(*lpos, label, fontsize=8.8, color=QUIET, ha=ha, va="center",
                bbox=dict(fc="white", ec="none", pad=1.2))


# ---- frames
frame(3.4, 1.0, 22.2, 10.4, "TSE module with switching", GREY_E)
frame(3.7, 5.5, 21.9, 9.7, "Switching module", BLUE_E, lw=1.3)

# ---- inputs from the rest of the system (left)
box(0.15, 6.2, 3.1, 8.6, "EEG encoder (1)", ["NODE_V2 copy, frozen", "e(t): 64-d, 64 Hz", "hazard h(t)"])
box(0.15, 4.1, 3.1, 5.3, "Fusion module (3)", ["F(t): not used"])
box(0.15, 1.7, 3.1, 3.5, "Audio encoder (2)", ["DAC encoder, frozen:", "mixture latents"])

# ---- switching module (top row)
box(4.0, 6.2, 7.9, 8.6, "Matching margin", ["NODE_V2 matcher: e(t) vs", "ŝc and x − ŝc (Mel),", "last 2 s, gives m(t)"])
box(8.6, 6.2, 12.5, 8.6, "Stay/switch filter", ["semi-Markov: dwell age,", "hazard h0[age] + wh·h(t),", "evidence β·m(t) → P(other)"], "blue")
box(13.2, 6.2, 17.1, 8.6, "Talker memory", ["DAC latents of 3 s: stay: ŝc,", "commit (P > θ): x − ŝc;", "starts as a random talker"], "blue")
box(17.8, 6.2, 21.7, 8.6, "Feedback encoder", ["DAC encoder, frozen:", "last 3 s of ŝc", "and of x − ŝc"])

# ---- generator path (bottom row)
box(4.6, 1.5, 9.4, 4.1, "Conditional generator", ["94 M DiT, flow matching on DAC", "latents, from mixture + noise,", "memory read by a learned pooling", "8 Euler steps"], "blue")
box(10.0, 1.5, 11.9, 4.1, "Decoder", ["DAC (frozen)", "to audio"])
box(12.5, 1.5, 16.9, 4.1, "Learned refiner", ["complex mask on the mixture STFT", "from x, ŝ, x − ŝ and phase;", "FiLM from the pooled memory;", "trained on −SI-SDR"], "blue")
box(17.5, 1.5, 21.2, 4.1, "Confidence gate", ["output (1 − w)·x + w·ŝc", r"w = $(1 - 2P_{other})_+^{\gamma}$"], "blue")
box(22.7, 2.0, 25.3, 3.6, "Attended talker", ["16 kHz"], "dark")

# ---- arrows: inputs
arrow([(3.1, 7.4), (4.0, 7.4)], "e(t)", (3.55, 7.68))
arrow([(3.1, 6.5), (3.55, 6.5), (3.55, 5.8), (10.55, 5.8), (10.55, 6.2)], "h(t)", (6.5, 5.97))
arrow([(3.1, 2.6), (4.6, 2.6)], "latents", (3.85, 2.85))

# ---- arrows: switching module
arrow([(7.9, 7.4), (8.6, 7.4)], "m(t)", (8.25, 7.68))
arrow([(12.5, 7.4), (13.2, 7.4)], "P", (12.85, 7.68))
arrow([(17.8, 7.4), (17.1, 7.4)], "z", (17.45, 7.68))
arrow([(19.75, 8.6), (19.75, 9.05), (5.95, 9.05), (5.95, 8.6)], "ŝc and x − ŝc (Mel)", (12.8, 9.28))

# ---- arrows: memory to generator and refiner, gate weight from the filter
arrow([(14.0, 6.2), (14.0, 5.1), (7.0, 5.1), (7.0, 4.1)], "memory", (9.7, 5.32))
arrow([(15.2, 6.2), (15.2, 4.1)], "memory", (15.32, 4.75), ha="left")
arrow([(11.6, 6.2), (11.6, 4.55), (19.35, 4.55), (19.35, 4.1)], r"w(t) from P$_{other}$", (17.9, 4.32))

# ---- generator path
for a, b in (((9.4, 2.8), (10.0, 2.8)), ((11.9, 2.8), (12.5, 2.8)), ((16.9, 2.8), (17.5, 2.8)),
             ((21.2, 2.8), (22.7, 2.8))):
    arrow([a, b])

# ---- causal feedback (dashed)
arrow([(24.0, 3.6), (24.0, 7.4), (21.7, 7.4)], None, dashed=True)
ax.text(24.2, 5.6, "ŝc (refiner output):\ncausal feedback", fontsize=8.8, color=QUIET, ha="left", va="center")

# ---- legend and loop note
for i, (fc, ec, txt) in enumerate([(GREY_F, GREY_E, "pretrained, frozen (NODE_V2 copy, DAC)"),
                                   (BLUE_F, BLUE_E, "trained / new in switch_tse"),
                                   (DARK_F, DARK_F, "output")]):
    x = 3.4 + i * 7.0
    ax.add_patch(FancyBboxPatch((x, -0.55), 0.45, 0.3, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=1.1))
    ax.text(x + 0.6, -0.4, txt, fontsize=9.5, color=INK, va="center")
ax.text(3.4, 0.45, "Closed loop in blocks of 1 s: each block samples the 4 s window ending at the block (50 ms cross-fade). "
        "Start: a neutral probe of [0, 4) s, the memory begins as a random talker. After a commit, memory refresh pauses for 2 s.",
        fontsize=8.8, color=QUIET, va="center")

OUT = pathlib.Path(__file__).resolve().parents[3] / "Docs" / "switch_tse_v2_block_diagram.png"
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
