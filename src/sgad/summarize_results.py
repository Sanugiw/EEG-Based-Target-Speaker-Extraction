"""
SGAD accuracy table from every <out_dir>/*.json written by train_sgad.py (folds of the same encoder + protocol
are merged; subject-independent "si" runs contribute a LOSO and a LOSAO row).

    python summarize_results.py                 # prints the table, writes <out_dir>/summary.md
"""

import argparse
import glob
import json
import os

import numpy as np

import sgad_config as cfg

ORDER = ["LOTO", "LOAO", "LOSO", "LOSAO"]


def sgad_metrics(test):
    """Newer files store SGAD's metrics directly; older ones store {"WD": ..., ..., "SGAD": ...}."""
    return test["SGAD"] if "SGAD" in test else test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=cfg.RESULTS_DIR)
    args = ap.parse_args()

    groups = {}
    for path in sorted(glob.glob(os.path.join(args.out_dir, "*.json"))):
        with open(path) as f:
            d = json.load(f)
        if "folds" not in d or "encoder" not in d["args"]:
            continue
        a = d["args"]
        tests = [("test", "LOSO" if a["protocol"] == "si" else a["protocol"].upper())]
        if a["protocol"] == "si":
            tests.append(("test_losao", "LOSAO"))
        for key, proto in tests:
            feat = cfg.run_tag(a.get("speech_file", cfg.SPEECH_FILE_W2V), a.get("window_sec", 1.0))
            g = groups.setdefault((a["encoder"], feat, proto, a.get("ablation", "none")), {})
            for fold in d["folds"]:
                g[fold["fold"]] = (sgad_metrics(fold[key])["acc"],
                                   fold.get("SGAD_W", fold.get("hyperparameters", {}).get("SGAD_W")))

    lines = ["| Encoder | Speech / window | Protocol | Folds | SGAD accuracy per fold (W) | SGAD accuracy (mean ± std) |",
             "|---|---|---|---|---|---|"]
    for key in sorted(groups, key=lambda k: (k[0], k[1], ORDER.index(k[2]), k[3])):
        folds = sorted(groups[key].items())
        accs = np.array([a for _, (a, _) in folds]) * 100
        per_fold = ", ".join(f"{a:.1f}% (W={w})" for a, (_, (_, w)) in zip(accs, folds))
        name = key[2] if key[3] == "none" else f"{key[2]} ({key[3]})"
        lines.append(f"| {key[0].upper()} | {key[1]} | {name} | {len(folds)} | {per_fold} | "
                     f"**{accs.mean():.1f} ± {accs.std():.1f}%** |")
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()
