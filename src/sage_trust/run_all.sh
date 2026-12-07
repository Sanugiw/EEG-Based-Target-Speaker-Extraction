#!/usr/bin/env bash
# Full comparison: plain SAGE vs SAGE + TRUST, 3 seeds (each seed = new random trial split + new init).
# Run from this folder inside tmux, ONE job at a time (shared GPU):  tmux new -s sagetrust 'bash run_all.sh'
# Every step is idempotent: finished checkpoints are skipped, so re-running resumes at the first missing arm.
set -e
PY=../../.venv/bin/python
SPLIT=${SPLIT:-trial}            # trial (notebook protocol) | stimulus (no test stimulus seen in training)
SEEDS=${SEEDS:-"42 43 44"}
$PY data.py                      # cache (skipped work is cheap)
for SEED in $SEEDS; do
  $PY train.py --arm baseline --seed $SEED --split $SPLIT
  $PY train.py --arm trust --cw posneg none pos --seed $SEED --split $SPLIT
  $PY evaluate.py --arm baseline trust_posneg trust_none trust_pos random_init --seed $SEED --split $SPLIT
done
$PY evaluate.py --summarize --split $SPLIT
# optional ablation (negatives of either ear):
#   $PY train.py --arm trust --neg any_ear --cw posneg --seed 42 && $PY evaluate.py --arm trustany_posneg --seed 42
