#!/usr/bin/env bash
# Wait for the cache build and the switch_tse training (PID 4182964) to finish, then run the gen_switch_tse
# pipeline (it runs alongside any other jobs on the GPU). From the project root:
#   tmux new -s gentse_wait 'bash src/gen_switch_tse/run_after.sh'
cd "$(dirname "$0")"
LOG=../../results/gen_switch_tse/logs
while pgrep -f "python data.py" >/dev/null || kill -0 4182964 2>/dev/null; do sleep 60; done
echo "switch_tse finished at $(date); starting gen_switch_tse" | tee "$LOG/start.log"
GST_OUT_DIR=/tmp/claude-1016/s/300128370085/scratchpad/gst_eval_check ../../.venv/bin/python evaluate.py \
  --split val --max_listens 1 --n_wav 0 --tag check 2>&1 | tee "$LOG/eval_check.log"
bash run_all.sh
