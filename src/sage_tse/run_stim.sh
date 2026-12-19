#!/bin/bash
# SAGE on switch_tse's stimulus-disjoint split (cache/checkpoints/results under .../stim_disjoint), then the test
# evaluation as is and with the EEG hemisphere-mirrored. Same GPU wait as run.sh.
#   cd src/sage_tse && tmux new -d -s sage_stim 'bash run_stim.sh 2>&1 | tee -a ../../checkpoints/sage_tse_stim.log'
set -e
export SAGE_TSE_SPLIT=stim
PY=../../.venv/bin/python
NEED=${NEED:-9000}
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
for s in 1 2 3; do $PY train.py --stage $s; done
$PY evaluate.py --ckpt stage3_best.pt --split test
$PY evaluate.py --ckpt stage3_best.pt --split test --mirror
echo "$(date '+%F %T') all done"
