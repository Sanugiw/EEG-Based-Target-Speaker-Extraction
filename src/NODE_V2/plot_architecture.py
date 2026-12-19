"""Draw Docs/NODE_V2_architecture.png.  Run: .venv/bin/python src/NODE_V2/plot_architecture.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FS = 38  # box text size
fig, ax = plt.subplots(figsize=(53, 25))
ax.set_xlim(0, 44); ax.set_ylim(-0.2, 22); ax.axis("off")
DARK, PURP = "#2f3e4e", "#6a46a8"
BLUE, LBLUE, ORANGE, PINK, LILAC, GREEN = "#dbeaf8", "#e7eef8", "#fdebd3", "#f7dde5", "#ede3f6", "#e0f1e2"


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


def box(x, y, w, h, title, body, fc, ec=DARK, lw=2.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.2", fc=fc, ec=ec, lw=lw))
    if title:
        label(x + w / 2, y + h / 2, title, body, FS)
    return x, y, w, h


def arrow(p, q, c=DARK, lw=3):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=32))


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L_ = lambda b: (b[0], b[1] + b[3] / 2)


ax.text(19, 21.4, "NODE_V2 side-aware encoder (convside_fs): causal, windows ≥ 2 s",
        ha="center", fontsize=48, fontweight="bold")

eeg = box(0.2, 7.6, 4.6, 4.0, "EEG", "62 ch, 128 Hz\n(Euclidean-\naligned)", LBLUE)
ad = box(5.3, 7.6, 3.4, 4.0, "Subject\nadapter", "62 × 62", LBLUE)
arrow(R(eeg), L_(ad))

ax.text(9.4, 18.2, "TIME BRANCH (fast): which talker?", fontsize=42, fontweight="bold", color="#1f5a99")
conv = box(9.4, 13.3, 6.0, 4.4, "Causal\ntime filters", "(23 ms, 0.1 s, 0.45 s)\n+ spatial filters\n128 → 64 Hz", BLUE)
fgru = box(15.9, 13.3, 2.6, 4.4, "Fast\nGRU", "recurrent\nmemory", BLUE)
et = box(19.0, 13.3, 3.9, 4.4, "EEG\nembedding", "e(t), 64-d\n@ 64 Hz", BLUE)

ax.text(9.4, 1.4, "SPECTRAL BRANCH (slow): when / where?", fontsize=42, fontweight="bold", color="#b8650a")
bp = box(9.4, 2.4, 6.2, 4.4, "Causal\nband power", "δ θ α β\n(FIR, 1 s avg)\nper electrode", ORANGE)
lat = box(16.0, 2.4, 6.8, 4.4, "Lateralization", "L = left − right\n(27 mirrored pairs)\n+ symmetric power S", ORANGE)
sgru = box(23.2, 2.4, 2.4, 4.4, "Slow\nGRU", "recurrent\nmemory", ORANGE)

arrow((8.7, 10.6), (10.4, 13.3)); arrow((8.7, 8.6), (10.4, 6.8))
for a, b in ((conv, fgru), (fgru, et), (bp, lat), (lat, sgru)):
    arrow(R(a), L_(b))

HX, HW = 26.2, 6.0
mat = box(HX, 15.6, HW, 3.4, "Matcher", "Pearson vs talker\nspeech embeddings", GREEN)
trk = box(HX, 10.0, HW, 3.6, "Tracker", "2 s margin\n+ ear evidence", LILAC)
ear = box(HX, 5.4, HW, 3.6, "Ear head", "signed L\n+ fast state", PINK)
haz = box(HX, 0.6, HW, 3.6, "Hazard head", "(slow state)", GREEN)

MX = HX + HW / 2
arrow((22.9, 17.3), L_(mat))
arrow((MX, 15.6), (MX, 13.6)); ax.text(MX + 0.2, 14.2, "margin", fontsize=32, color="#555")
arrow((MX, 9.0), (MX, 10.0)); ax.text(MX + 0.2, 9.3, "ear", fontsize=32, color="#555")
arrow((20.8, 13.3), (HX, 8.4))
ax.plot([19.4, 19.4], [6.8, 7.6], color=DARK, lw=4, solid_capstyle="projecting")
arrow((19.4, 7.6), (HX, 7.6), lw=4)
ax.text(22.8, 7.85, "signed L", ha="center", fontsize=32, color="#555")
arrow((25.6, 3.6), (HX, 2.6))

# output panel
PX, PW = 32.8, 11.0
ax.add_patch(FancyBboxPatch((PX, 0.0), PW, 20.6, boxstyle="round,pad=0,rounding_size=0.3",
                            fc="#faf8fd", ec=PURP, lw=4))
CX = PX + PW / 2
ax.text(CX, 19.8, "OUTPUT SIGNALS", ha="center", fontsize=44, fontweight="bold", color="#553a8c")
outs = [(14.6, BLUE, "①  EEG embedding e(t)", "64-d feature @ 64 Hz\n→ K, V of fusion module"),
        (10.0, LILAC, "②  Gate g(t)", "P(talker A attended)\nevery 0.25 s"),
        (5.4, PINK, "③  Ear logit", "attended ear, left / right\nevery 0.25 s"),
        (0.6, GREEN, "④  Hazard h(t)", "P(attention switch)\n→ switch times,\nfusion temperature")]
for y, c, hd, bd in outs:
    box(PX + 0.4, y, PW - 0.8, 4.2 if y > 1 else 4.4, "", "", c, ec=PURP)
    ax.text(CX, y + 3.4, hd, ha="center", va="center", fontsize=42, fontweight="bold")
    ax.text(CX, y + 1.5, bd, ha="center", va="center", fontsize=FS * 0.82, linespacing=1.35)

OX = PX + 0.4
arrow((22.9, 15.0), (OX, 15.0), c=PURP, lw=4)
arrow(R(trk), (OX, 12.0), c=PURP, lw=4)
arrow(R(ear), (OX, 7.3), c=PURP, lw=4)
arrow(R(haz), (OX, 2.6), c=PURP, lw=4)

fig.savefig("Docs/NODE_V2_architecture.png", dpi=75, bbox_inches="tight")
