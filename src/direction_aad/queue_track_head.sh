#!/usr/bin/env bash
# Speech-tracking head (option A) on the five unseen-mixture folds, then its ablations.
# Waits for the GPU to be idle (the jobs running on 2026-12-16: eeg_diffusion direct_eeg_flow and sage_tse stage 1).
# Run from the project root:  tmux new -d -s aasd_track 'bash src/direction_aad/queue_track_head.sh'
set -euo pipefail
export LC_ALL=C TZ=Asia/Colombo
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src CUDA_VISIBLE_DEVICES=0
LOGS=results/direction_aad/logs
mkdir -p "$LOGS"

ready=0
while ((ready < 2)); do
  apps=$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
  gpu_stats=$(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits 2>/dev/null || true)
  read -r gpu_busy gpu_free <<< "${gpu_stats//,/ }"
  if [[ $gpu_busy =~ ^[0-9]+$ && $gpu_free =~ ^[0-9]+$ ]] && ((apps == 0 && gpu_busy <= 10 && gpu_free >= 8192)); then
    ready=$((ready + 1))
  else
    ready=0
  fi
  printf '%s GPU apps %s, busy %s%%, free %s MiB, ready %s/2\n' \
    "$(date '+%F %T %Z')" "$apps" "${gpu_busy:-unknown}" "${gpu_free:-unknown}" "$ready"
  if ((ready < 2)); then
    sleep 60
  fi
done

run() {  # run <output name> [extra flags...]
  local name=$1; shift
  printf '%s starting %s\n' "$(date '+%F %T %Z')" "$name"
  .venv/bin/python -u -m src.direction_aad.track_head --out "results/direction_aad/$name" "$@" \
    2>&1 | tee -a "$LOGS/$name.log"
}

run track_head_5fold_seed42                                   # main: adapter, size L, K 8, D 0.5 s, dpcc
run track_head_no_adapter_5fold_seed42 --no-adapter --skip-ridge
run track_head_infonce_5fold_seed42 --loss infonce --skip-ridge
run track_head_k1_5fold_seed42 --k 1 --skip-ridge
run track_head_delay025_5fold_seed42 --delay 0.25 --skip-ridge
run track_head_sizeS_5fold_seed42 --size S --skip-ridge
printf '%s all tracking-head runs finished\n' "$(date '+%F %T %Z')"
