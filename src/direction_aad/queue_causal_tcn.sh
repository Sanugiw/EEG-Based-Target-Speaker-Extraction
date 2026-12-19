#!/usr/bin/env bash
# Run from the project root. Keep this process in a detached tmux session.
set -euo pipefail
export LC_ALL=C TZ=Asia/Colombo
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0

max_cpu_busy=30
max_gpu_busy=10
min_gpu_memory=8192
ready=0

cpu_ticks() {
  awk '$1 == "cpu" {printf "%.0f %.0f\n", $2 + $3 + $4 + $5 + $6 + $7 + $8 + $9, $5; exit}' /proc/stat
}

while ((ready < 2)); do
  read -r total_start idle_start < <(cpu_ticks)
  sleep 5
  read -r total_end idle_end < <(cpu_ticks)
  elapsed=$((total_end - total_start))
  cpu_busy=100
  if ((elapsed > 0)); then
    cpu_busy=$((100 - 100 * (idle_end - idle_start) / elapsed))
  fi
  gpu_stats=$(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits 2>/dev/null || true)
  read -r gpu_busy gpu_free <<< "${gpu_stats//,/ }"
  if [[ $gpu_busy =~ ^[0-9]+$ && $gpu_free =~ ^[0-9]+$ ]] &&
     ((cpu_busy <= max_cpu_busy && gpu_busy <= max_gpu_busy && gpu_free >= min_gpu_memory)); then
    ready=$((ready + 1))
  else
    ready=0
  fi
  printf '%s CPU %s%%, GPU %s%%, GPU free %s MiB, ready %s/2\n' \
    "$(date '+%F %T %Z')" "$cpu_busy" "${gpu_busy:-unknown}" "${gpu_free:-unknown}" "$ready"
  if ((ready < 2)); then
    sleep 25
  fi
done

printf '%s starting the five-fold causal TCN comparison\n' "$(date '+%F %T %Z')"
exec .venv/bin/python -u -m src.direction_aad.causal_tcn \
  --reference results/direction_aad/trial_split_5fold_seed42 \
  --out results/direction_aad/causal_tcn_trial_split_5fold_seed42
