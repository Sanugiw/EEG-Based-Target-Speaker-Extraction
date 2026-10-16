"""
Paper Table 1 layout for this implementation: decoding accuracy at decision windows 0.5 / 1 / 2 s.
  AASDNet  = stage-1 test accuracy (non-streaming, window-only decision)
  SAASDNet = stage-3 test accuracy (streaming decision)
Reads results/saasdnet/table1/w0.5, w1.0 and w2.0.

    python src/saasdnet/summarize_table1.py
"""

import json
import os

import saasd_config as cfg

RUNS = {"0.5 s": "table1/w0.5", "1 s": "table1/w1.0", "2 s": "table1/w2.0"}
PAPER = {  # Ding et al., ICASSP 2026, Table 1 (MS-AASD): (Mel, W2V)
    "AASDNet": {"0.5 s": (72.9, 78.4), "1 s": (74.3, 79.9), "2 s": (76.7, 81.1)},
    "SAASDNet": {"0.5 s": (75.8, 81.5), "1 s": (78.2, 83.6), "2 s": (80.1, 84.5)},
}


def main():
    ours = {}
    for w, sub in RUNS.items():
        path = os.path.join(cfg.RESULTS_DIR, sub, "3stage_results.json")
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            ours[w] = {k: 100 * d[k]["test_accuracy"] for k in ("stage1", "stage3") if k in d}

    cols = list(RUNS)
    lines = ["| Model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, stage in (("AASDNet (ours, non-streaming, stage 1)", "stage1"),
                        ("SAASDNet (ours, streaming, stage 3)", "stage3")):
        cells = [f"{ours[w][stage]:.1f}" if w in ours and stage in ours[w] else "pending" for w in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    for name in ("AASDNet", "SAASDNet"):
        cells = [f"{PAPER[name][w][0]:.1f} / {PAPER[name][w][1]:.1f}" for w in cols]
        lines.append(f"| {name} (paper, MS-AASD, Mel / W2V) | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(cfg.RESULTS_DIR, "table1.md"), "w") as f:
        f.write(table + "\n\nOurs: AASD, improved model (band-power speaker-head decision; speech features unused, "
                        "so Mel and W2V give the same result), fixed 8:1:1 stimulus split (saasd_config.SPLIT).\n")


if __name__ == "__main__":
    main()
