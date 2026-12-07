#!/usr/bin/env bash
# Follow-up to run_all.sh (seed 42 already done): (1) fine-tune arms for seed 42, (2) seeds 43 and 44.
# Fine-tune arms = stage 1 with either-ear negatives (s1any), stage 2 fine-tunes encoder (lr 1e-5) + gate (1e-4).
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../../.venv/bin/python
FT="trustftany_none trustftany_pos"
$PY train.py --arm trust --ft --neg any_ear --cw none pos --seed 42
$PY evaluate.py --arm $FT --seed 42
for SEED in 43 44; do
  $PY train.py --arm baseline --seed $SEED
  $PY train.py --arm trust --cw posneg none --seed $SEED
  $PY train.py --arm trust --ft --neg any_ear --cw none pos --seed $SEED
  $PY evaluate.py --arm baseline trust_posneg trust_none $FT random_init --seed $SEED
  $PY evaluate.py --summarize --split trial
done
echo "ALL DONE $(date)"
