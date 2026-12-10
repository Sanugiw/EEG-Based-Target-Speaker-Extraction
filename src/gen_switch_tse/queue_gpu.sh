#!/bin/bash
# Run a command once the GPU has enough free memory (the RTX 3090 is shared); never falls back to the CPU.
#   bash queue_gpu.sh <min_free_MiB> <command> [args...]
#   e.g. bash queue_gpu.sh 8000 ../../.venv/bin/python train.py --stage gen
# Checks every 2 min; logs while waiting. Run it from the folder the command expects (src/gen_switch_tse). Copied from src/switch_tse.
need=$1; shift
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  [ "$free" -ge "$need" ] && break
  echo "$(date '+%F %T') waiting for GPU memory: ${free} MiB free, need ${need} MiB"
  sleep 120
done
echo "$(date '+%F %T') ${free} MiB free on the GPU: starting $*"
exec "$@"
