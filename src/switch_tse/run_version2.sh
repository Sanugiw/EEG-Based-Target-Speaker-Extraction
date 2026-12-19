#!/bin/bash
# Version 2 (final system), one chain: DAC-memory generator (memgen.py, resumes) -> learned refiner on it (refiner.py:
# cache, training, test with a correct memory) -> closed loop with the refiner -> diagnosis -> report.
# Each GPU step waits for free GPU memory (queue_gpu.sh, never the CPU).
#   tmux new -d -s switchtse_v2 'bash run_version2.sh'     (from src/switch_tse; log: results/switch_tse/v2/version2.log)
cd "$(dirname "$0")"
export SWITCH_TSE_NORMALIZE=1  # the report and artifact paths below are for the normalised v2 run
PY=../../.venv/bin/python
OUT=../../results/switch_tse/v2
exec > >(grep --line-buffered -v Warning | tee -a $OUT/version2.log) 2>&1
log() { echo "$(date '+%F %T') $*"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu() {                                  # gpu <min free MiB> <args>: queued on free GPU memory; on a failure (e.g. out
  local need=$1; shift                   # of memory while the GPU is shared) wait 5 min and retry, up to 4 times; every
  for try in 1 2 3 4; do                 # step resumes or redoes only its own unfinished part
    bash queue_gpu.sh "$need" $PY "$@" && return 0
    log "failed (try $try): $*; retrying in 5 min"; sleep 300
  done
  log "giving up: $*"; return 1
}
set -eo pipefail
free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
[ "$free" -ge 4 ] || { log "only ${free} GB free on disk, not starting"; exit 1; }
log "generator with the DAC-latent memory (fine-tuning; warm start from memgen_best.pt, resumes from memgen_last.pt)"
gpu 9000 memgen.py
log "learned refiner: smoke test, cache, training, test with a correct memory"
gpu 6000 refiner.py --cache --smoke
gpu 6000 refiner.py --smoke
rm -f ../../cache/switch_tse/v2/refiner_dac_smoke.npz
gpu 6000 refiner.py --cache
gpu 6000 refiner.py
gpu 6000 refiner.py --eval
log "closed loop, version 2"
gpu 6000 evaluate.py --refiner              # memgen_best.pt, 8 steps, mask power 1 (the defaults)
log "diagnosis"
$PY diagnose.py --loop test_loop_memgen_best_dacmem_refiner.json
log "report"
~/.venvs/docs/bin/python report/make_report.py
log "version 2 finished"
