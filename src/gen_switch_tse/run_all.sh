#!/bin/bash
# NeuroDAC-Flow end to end: data cache -> generator -> cleaner -> test evaluation (OP1 clean, OP2/OP3 loop).
# The RTX 3090 is shared: every GPU step waits until enough GPU memory is free (queue_gpu.sh). Every step resumes or
# skips finished work, so rerunning this script continues where it stopped.
#   tmux new -d -s ndf 'bash run_all.sh'        (from src/gen_switch_tse; log: results/gen_switch_tse/ndf/run_all.log)
cd "$(dirname "$0")"
PY=../../.venv/bin/python
OUT=../../results/gen_switch_tse/ndf
CK=../../checkpoints/gen_switch_tse/ndf
mkdir -p "$OUT" "$CK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec > >(grep --line-buffered -v -i "warn\|weight_norm\|WeightNorm\|torch.load\|^  warnings\|FutureWarning" | tee -a "$OUT/run_all.log") 2>&1
log() { echo "$(date '+%F %T') $*"; }
set -eo pipefail
free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
[ "$free" -ge 6 ] || { log "only ${free} GB free on disk, not starting"; exit 1; }

# Queued behind the team's two GPU queues (one GPU job at a time): eeg_diffusion/solospeech (run_all.sh + its
# training) and switch_tse's refiner queue (run_refiner.sh, memgen.py, refiner.py). Then the GPU memory check.
# Also behind switch_tse/run_version2.sh (its closed-loop evaluation, diagnosis and report run first).
busy() { pgrep -f "solospeech/run_all.sh|solospeech.train|switch_tse/run_refiner.sh|switch_tse/run_version2.sh|memgen.py|refiner.py" >/dev/null; }
while busy; do
  log "queued: waiting for the solospeech and switch_tse refiner jobs to finish ($(nvidia-smi --query-gpu=memory.free --format=csv,noheader) free)"
  sleep 600
done
log "solospeech and switch_tse refiner jobs finished"

log "data cache"
bash queue_gpu.sh 2000 $PY data.py
log "generator (warm start from switch_tse v2)"
[ -f "$CK/GEN_DONE" ] || { bash queue_gpu.sh 7500 $PY train.py --stage gen; touch "$CK/GEN_DONE"; }
log "cleaner"
[ -f "$CK/CLEANER_DONE" ] || { bash queue_gpu.sh 5000 $PY train.py --stage cleaner; touch "$CK/CLEANER_DONE"; }
log "test evaluation"
bash queue_gpu.sh 5000 $PY evaluate.py --mode all
log "finished"
