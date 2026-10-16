#!/usr/bin/env bash
# LateralGAT with 2 s windows on all 18 LOSO folds: the full model, then one change at a time.
# Run from the project root (about 1-1.5 h per run; finished folds are skipped on a rerun):
#   nohup bash src/lateral_gat/run_ablations.sh > results/lateral_gat/ablations.log 2>&1 &
set -euo pipefail

export PYTHONPATH=src
PY=.venv/bin/python
OUT=results/lateral_gat
mkdir -p "$OUT"

run() {
    local name=$1
    shift
    "$PY" src/lateral_gat/train_loso.py --output-dir "$OUT/$name" "$@"
}

run full_2s                                          # EA + kNN graph + antisymmetric readout + mirror aug
run no_graph_2s       --graph none --skip-baselines  # same network, no message passing between channels
run flatten_2s        --readout flatten --skip-baselines  # unconstrained readout instead of left-minus-right
run no_mirror_aug_2s  --mirror-prob 0 --skip-baselines    # no hemisphere-swap augmentation
run zscore_2s         --alignment zscore             # per-channel z-score instead of Euclidean alignment

"$PY" src/lateral_gat/summarize.py
