#!/bin/bash
# v2 run of switch_tse, queued behind other GPU pipelines.
#   bash run_v2.sh <pid> [<pid> ...]     # starts when ANY of these processes has exited (one of the user's pipelines
#                                        # finished), there are >= 3 GB free on disk and >= 8 GB free on the GPU
#   bash run_v2.sh                       # no pids: start as soon as disk / GPU allow (DISK_MIN_GB=1 bash ... to lower
#                                        # the disk threshold; the remaining steps write little new data)
# Steps (each skipped when already done): caches -> Stage 1 switching (+ evidence + filter refit on validation)
# -> Stage 2 generator -> NODE_V2-before-Stage-1 comparison -> clean-memory test -> closed-loop test.
# Stops at the first error.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
log() { echo "$(date '+%F %T') $*"; }
pids="$*"
n=$(echo $pids | wc -w)

while true; do
  alive=0
  for p in $pids; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
  disk=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  gpu=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
  if { [ "$n" -eq 0 ] || [ "$alive" -lt "$n" ]; } && [ "$disk" -ge "${DISK_MIN_GB:-3}" ] && [ "$gpu" -ge 8000 ]; then break; fi
  log "waiting: $alive/$n watched pipelines running, ${disk} GB disk free (need ${DISK_MIN_GB:-3}), ${gpu} MiB GPU free (need 8000)"
  sleep 300
done

set -eo pipefail
log "starting v2"
[ -f ../../cache/switch_tse/v2/latent_stats.npz ] || $PY data.py
$PY train.py --stage all
[ -f ../../cache/switch_tse/v2/evidence_node_pretrained.npz ] || $PY evidence.py      # NODE_V2 before Stage 1,
[ -f ../../results/switch_tse/v2/switch_oracle_node_pretrained_node.json ] || \
  $PY switch.py --run node_pretrained --evidence node                                     # for comparison
$PY -c "import json, sys; sys.exit('val_nll' not in json.load(open('../../results/switch_tse/v2/switch_oracle_v2sw_node.json'))['Stay/switch filter + EEG hazard'])" || \
  $PY switch.py --run v2sw --evidence node                       # refit again with the validation NLL recorded
[ -f ../../results/switch_tse/v2/test_clean.json ] || $PY evaluate.py --mode clean
[ -f ../../results/switch_tse/v2/test_loop.json ] || $PY evaluate.py --mode loop
log "v2 finished"
