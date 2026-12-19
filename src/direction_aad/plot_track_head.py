"""Draw Docs/track_head_architecture.png (track_head.py, size L, k = 8, 0.5 s lags, InfoNCE loss).
Run: .venv/bin/python src/direction_aad/plot_track_head.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FS = 38
fig, ax = plt.subplots(figsize=(53, 22))
ax.set_xlim(0, 44); ax.set_ylim(0, 18.5); ax.axis("off")
DARK, PURP = "#2f3e4e", "#6a46a8"
BLUE, LBLUE, ORANGE, PINK, LILAC, GREEN = "#dbeaf8", "#e7eef8", "#fdebd3", "#f7dde5", "#ede3f6", "#e0f1e2"


def box(x, y, w, h, text, fc, bold=False, ec=DARK, lw=2.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.2", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS,
            fontweight="bold" if bold else "normal", linespacing=1.4)
    return x, y, w, h


def arrow(p, q, c=DARK, lw=3):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=32))


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L_ = lambda b: (b[0], b[1] + b[3] / 2)

ax.text(22, 17.8, "Speech-tracking head: which talker does the EEG follow?",
        ha="center", fontsize=48, fontweight="bold")

# EEG path
ax.text(0.3, 15.6, "EEG PATH", fontsize=42, fontweight="bold", color="#1f5a99")
e = [box(0.3, 10.6, 4.6, 4.4, "EEG\n62 ch\n128 → 64 Hz", LBLUE),
     box(5.6, 10.6, 4.0, 4.4, "Subject\nadapter\n62 × 62", LBLUE),
     box(10.3, 10.6, 4.4, 4.4, "Spatial\nfilters\n62 → 16", BLUE),
     box(15.4, 10.6, 5.6, 4.4, "Temporal filter\nper channel\nEEG lags 0–0.5 s", BLUE),
     box(21.7, 10.6, 4.4, 4.4, "8 EEG\ncomponents\nr₁…r₈(t)", BLUE, bold=True)]

# speech path
ax.text(0.3, 6.6, "SPEECH PATH (each talker separately)", fontsize=42, fontweight="bold", color="#b8650a")
s = [box(0.3, 1.0, 6.4, 5.0, "Talker A / B\naudio stream", ORANGE),
     box(7.4, 1.0, 7.3, 5.0, "18 features\n9 envelopes\n(broadband + 8 bands)\n+ 9 onsets, 1–8 Hz", ORANGE),
     box(15.4, 1.0, 5.6, 5.0, "Speech tower\nsmall dilated\nconv net", ORANGE),
     box(21.7, 1.0, 4.4, 5.0, "8 speech\ncomponents\ns₁…s₈(t)", ORANGE, bold=True)]

for row in (e, s):
    for a, b in zip(row, row[1:]):
        arrow(R(a), L_(b))

corr = box(27.4, 5.3, 5.4, 6.0, "Pearson r\nper component\n\nweighted sum\nover the 8", LILAC, bold=True)
score = box(33.6, 5.8, 4.4, 5.0, "Score\nper talker\n\n2 / 4 / 8 s\nwindows", PINK, bold=True)
out = box(38.8, 4.8, 4.9, 7.0, "Attended\ntalker\n=\nhigher\nscore", GREEN, bold=True, ec=PURP, lw=4)

arrow(R(e[-1]), (29.6, 11.3)); arrow(R(s[-1]), (29.6, 5.3))
arrow(R(corr), L_(score)); arrow(R(score), L_(out), c=PURP, lw=4)

ax.text(27.4, 15.6, "Training: InfoNCE, attended vs ignored talker", fontsize=36, color="#444", style="italic")
ax.text(27.4, 14.6, "(+ both talkers shifted 6 s as negatives)", fontsize=36, color="#444", style="italic")

fig.savefig("Docs/track_head_architecture.png", dpi=60, bbox_inches="tight")
