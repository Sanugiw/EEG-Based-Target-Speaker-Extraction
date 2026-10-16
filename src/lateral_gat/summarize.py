"""Table of all LateralGAT runs: results/lateral_gat/*/summary.json -> results/lateral_gat/summary.md.

Each row is one run (output directory), with the settings that distinguish
it, the mean balanced accuracy over its folds (raw and per-subject centered),
the band-power baseline, and the subjects whose 95% CI lies below chance.

Example:
    PYTHONPATH=src python src/lateral_gat/summarize.py
"""

import argparse
import json
from pathlib import Path


SETTINGS = ["window_seconds", "alignment", "graph", "readout", "mirror_prob"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results/lateral_gat")
    args = parser.parse_args()

    root = Path(args.results_dir)
    lines = [
        "| Run | Window (s) | Alignment | Graph | Readout | Mirror aug | Folds | Bal. acc | Centered | Band power | CI below chance |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for summary_path in sorted(root.glob("*/summary.json")):
        summary = json.loads(summary_path.read_text())
        config = json.loads((summary_path.parent / "config.json").read_text())
        settings = [str(config[key]) for key in SETTINGS]
        folds = len(summary["test_bal_acc"]["per_fold"])
        bandpower = f"{summary['bandpower']['mean']:.3f}" if "bandpower" in summary else "-"
        lines.append(
            f"| {summary_path.parent.name} | " + " | ".join(settings) + f" | {folds} | "
            f"{summary['test_bal_acc']['mean']:.3f} | {summary['centered_test_bal_acc']['mean']:.3f} | "
            f"{bandpower} | {', '.join(summary['below_chance']) or '-'} |"
        )
    table = "\n".join(lines) + "\n"
    (root / "summary.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
