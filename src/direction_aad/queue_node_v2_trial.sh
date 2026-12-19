#!/usr/bin/env bash
# Run from the project root in a detached tmux session.
set -euo pipefail
export LC_ALL=C TZ=Asia/Colombo
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src CUDA_VISIBLE_DEVICES=0

while tmux has-session -t '=aasd_causal_tcn' 2>/dev/null; do
  printf '%s waiting for the scheduled causal TCN run\n' "$(date '+%F %T %Z')"
  sleep 60
done

ready=0
while ((ready < 2)); do
  cpu=$(vmstat 5 2 | awk 'END {print 100 - $15}')
  gpu_stats=$(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits 2>/dev/null || true)
  read -r gpu_busy gpu_free <<< "${gpu_stats//,/ }"
  if [[ $cpu =~ ^[0-9]+$ && $gpu_busy =~ ^[0-9]+$ && $gpu_free =~ ^[0-9]+$ ]] &&
     ((cpu <= 30 && gpu_busy <= 10 && gpu_free >= 8192)); then
    ready=$((ready + 1))
  else
    ready=0
  fi
  printf '%s CPU %s%%, GPU %s%%, GPU free %s MiB, ready %s/2\n' \
    "$(date '+%F %T %Z')" "$cpu" "${gpu_busy:-unknown}" "${gpu_free:-unknown}" "$ready"
  if ((ready < 2)); then
    sleep 25
  fi
done

printf '%s starting matched NODE_V2 ear comparison\n' "$(date '+%F %T %Z')"
exec .venv/bin/python -u -m src.direction_aad.node_v2_trial \
  --reference results/direction_aad/trial_split_5fold_seed42 \
  --out results/direction_aad/node_v2_ear_trial_split_5fold_seed42
