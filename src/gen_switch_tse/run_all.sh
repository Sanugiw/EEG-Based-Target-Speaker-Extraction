#!/usr/bin/env bash
# Full gen_switch_tse pipeline, resumable (every stage restarts from its last.pt). From the project root:
#   tmux new -s gentse 'bash src/gen_switch_tse/run_all.sh'
set -euo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../results/gen_switch_tse/logs
mkdir -p "$LOG"
export PYTHONUNBUFFERED=1

if [ ! -f ../../cache/gen_switch_tse/kmeans.npy ] || [ ! -f ../../cache/gen_switch_tse/latent_stats.npz ]; then
  $PY data.py 2>&1 | tee "$LOG/data.log"
  # evaluation check on one val listen (untrained weights), before hours of training
  GST_OUT_DIR=/tmp/gst_eval_check $PY evaluate.py --split val --max_listens 1 --n_wav 0 --tag check 2>&1 | tee "$LOG/eval_check.log"
fi
for s in 0 1 2 3; do
  $PY train.py --stage $s 2>&1 | tee -a "$LOG/stage$s.log"
done
$PY evaluate.py --split test --oracle_gate 2>&1 | tee "$LOG/eval_test.log"
