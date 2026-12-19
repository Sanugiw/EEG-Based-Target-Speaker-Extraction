#!/bin/bash
# Queued SAGE reference run: waits until none of this user's other jobs is on the GPU and >= NEED MiB are free
# (one training job at a time; never falls back to the CPU), then stages 1-3 and the test evaluation.
#   cd src/sage_tse && tmux new -d -s sage_tse 'bash run.sh 2>&1 | tee -a ../../checkpoints/sage_tse/run.log'
set -e
NEED=${NEED:-9000}
PY=../../.venv/bin/python
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  mine=0
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    [ "$(ps -o user= -p $p 2>/dev/null)" = "$USER" ] && mine=$((mine + 1))
  done
  [ "$mine" -eq 0 ] && [ "$free" -ge "$NEED" ] && break
  echo "$(date '+%F %T') waiting: $mine of your jobs on the GPU, ${free} MiB free (need ${NEED})"
  sleep 120
done
echo "$(date '+%F %T') GPU free: starting"
for s in 1 2 3; do $PY train.py --stage $s; done
$PY evaluate.py --ckpt stage3_best.pt --split test
echo "$(date '+%F %T') all done"
