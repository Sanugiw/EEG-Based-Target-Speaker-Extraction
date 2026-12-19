"""Draw Docs/NODE_V2_ear_decoder_architecture.png.  Run: .venv/bin/python src/NODE_V2/plot_ear_decoder.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FS = 28  # box text size
SX = 1.18  # horizontal stretch
fig, ax = plt.subplots(figsize=(32 * SX, 17))
ax.set_xlim(0, 32 * SX); ax.set_ylim(0, 17); ax.axis("off")


def label(cx, cy, title, body, fs):
    """Bold title, then smaller normal-weight body, centred as one block at (cx, cy)."""
    fb, ls, gap = fs * 0.82, 1.35, fs * 0.35
    nt = title.count("\n") + 1
    nb = body.count("\n") + 1 if body else 0
    ht = nt * fs * ls
    total = ht + (gap + nb * fb * ls if body else 0)
    ax.annotate(title, (cx, cy), xytext=(0, total / 2), textcoords="offset points", ha="center", va="top",
                fontsize=fs, fontweight="bold", linespacing=ls)
    if body:
        ax.annotate(body, (cx, cy), xytext=(0, total / 2 - ht - gap), textcoords="offset points", ha="center",
                    va="top", fontsize=fb, linespacing=ls)


def box(x, y, w, h, title, body, fc, ec="#2f3e4e", lw=2.5):
    ax.add_patch(FancyBboxPatch((x * SX, y), w * SX, h, boxstyle="round,pad=0,rounding_size=0.2",
                                fc=fc, ec=ec, lw=lw))
    label((x + w / 2) * SX, y + h / 2, title, body, FS)
    return x, y, w, h


def arrow(p, q, c="#2f3e4e"):
    ax.annotate("", (q[0] * SX, q[1]), (p[0] * SX, p[1]), arrowprops=dict(arrowstyle="-|>", color=c, lw=3, mutation_scale=30))


BLUE, LBLUE, ORANGE, PINK, PURPLE = "#dbeaf8", "#e7eef8", "#fdebd3", "#f7dde5", "#ede3f6"
ax.text(16 * SX, 16.3, "NODE_V2 ear decoder: causal, EEG only, left/right attended ear",
        ha="center", fontsize=36, fontweight="bold")

H, YT, YB = 4.0, 10.6, 1.0  # box height, top row y, bottom row y
eeg = box(0.1, 6.3, 4.0, 4.0, "EEG", "62 ch, 128 Hz\n(scaled,\nclipped ±8)", LBLUE)

ax.text(4.7 * SX, 15.0, "TIME PATH (fast): temporal EEG dynamics", fontsize=30, fontweight="bold", color="#1f5a99")
t = [box(4.7, YT, 3.4, H, "Subject\nadapter", "62 × 62\n(per subject)", LBLUE),
     box(8.6, YT, 3.6, H, "Spatial\nfilters", "62 → 32 ch\n(1×1 conv)", BLUE),
     box(12.7, YT, 5.2, H, "Causal time filters", "3 parallel windows:\n23 ms, 0.1 s, 0.45 s\n128 → 64 Hz", BLUE),
     box(18.4, YT, 3.0, H, "Fast GRU", "64-d state", BLUE)]

ax.text(5.6 * SX, 5.4, "LATERALIZATION PATH (slow): which hemisphere?", fontsize=30, fontweight="bold", color="#b8650a")
l = [box(4.7, YB, 4.6, H, "Causal\nband power", "δ θ α β, 1 s avg\nper electrode (log)", ORANGE),
     box(9.8, YB, 4.6, H, "L = left − right", "27 mirrored pairs\n× 4 bands\n= 108 features", ORANGE),
     box(14.9, YB, 3.0, H, "Linear", "108 → 32\nGELU", ORANGE),
     box(18.4, YB, 3.0, H, "Slow GRU", "32-d state", ORANGE)]

cat = box(22.2, 5.8, 3.4, 5.0, "Concatenate", "64 + 32\n→ LayerNorm\n→ Linear", PINK)
logit = box(26.1, 6.3, 2.8, 4.0, "Ear logit", "per frame\n@ 64 Hz", PINK)
out = box(29.4, 4.8, 2.6, 7.0, "LEFT /\nRIGHT", "sign of the\nlast 0.5 s\naverage\n\nread every\n2 s", PURPLE,
          ec="#6a46a8", lw=3.5)

R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L_ = lambda b: (b[0], b[1] + b[3] / 2)
arrow((4.1, 9.3), (4.9, YT)); arrow((4.1, 7.3), (4.9, YB + H))
for row in (t, l):
    for a, b in zip(row, row[1:]):
        arrow(R(a), L_(b))
arrow(R(t[-1]), (23.9, 10.8)); arrow(R(l[-1]), (23.9, 5.8))
arrow(R(cat), L_(logit)); arrow(R(logit), L_(out), c="#6a46a8")

fig.savefig("Docs/NODE_V2_ear_decoder_architecture.png", dpi=90, bbox_inches="tight")
