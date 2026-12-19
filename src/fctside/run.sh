#!/bin/bash
# Full fctside run, each GPU step queued on free GPU memory (queue_gpu.sh, never the CPU):
#   train -> test metrics (normal + mirrored EEG, vs convside) + evidence export
#   -> switch_tse's Option A perfect-extractor test on this encoder's evidence (sidemap.py)
#   tmux new -d -s fctside 'bash run.sh 2>&1 | tee -a ../../results/fctside/run.log'
cd "$(dirname "$0")"
PY=../../.venv/bin/python
set -eo pipefail
log() { echo "$(date '+%F %T') $*"; }
log "fctside run: training"
bash ../switch_tse/queue_gpu.sh 3000 $PY train.py
log "test metrics + evidence export"
bash ../switch_tse/queue_gpu.sh 1500 $PY evaluate.py
log "Option A perfect-extractor test (switch_tse/sidemap.py)"
cd ../switch_tse
bash queue_gpu.sh 1500 $PY sidemap.py --evidence ../../cache/fctside/evidence_fctside.npz --tag sidemap_fctside
log "fctside run finished"
