#!/bin/bash
# direction_aad ear decoder (no adapter) as the ear of Option A: train + evidence -> side-map filter with a perfect
# extractor -> closed loop with the unchanged generator and refiner. Each GPU step queued on free GPU memory.
#   tmux new -d -s direar 'cd src/switch_tse && bash run_direar.sh'     (log: results/switch_tse/v2/direar.log)
cd "$(dirname "$0")"
export SWITCH_TSE_NORMALIZE=1 SWITCH_TSE_SIDEMAP_TAG=direar
PY=../../.venv/bin/python
OUT=../../results/switch_tse/v2
exec > >(grep --line-buffered -v Warning | tee -a $OUT/direar.log) 2>&1
set -eo pipefail
log() { echo "$(date '+%F %T') $*"; }
free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
[ "$free" -ge 4 ] || { log "only ${free} GB free on disk, not starting"; exit 1; }
log "ear decoder: train, test, evidence"
bash queue_gpu.sh 3000 $PY direar.py
bash queue_gpu.sh 3000 $PY direar.py --export
log "side-map filter, perfect extractor"
bash queue_gpu.sh 2000 $PY sidemap.py
log "closed loop (unchanged generator, refiner)"
bash queue_gpu.sh 6000 $PY evaluate.py --switch sidemap --refiner --tag test_loop_direar_sidemap_dacmem_refiner
log "direar finished"
