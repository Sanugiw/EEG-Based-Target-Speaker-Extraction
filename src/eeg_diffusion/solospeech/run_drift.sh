#!/usr/bin/env bash
# Drifting-model generator in place of DDIM; DAC, NODE_V2, conditioner and uDiT as in `proposed`, initialised from it.
#   tmux new -s solospeech_drift 'bash src/eeg_diffusion/solospeech/run_drift.sh'      (from the project root)
# Resumable (--resume auto); a finished run (DONE) is skipped.
set -u
set -o pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
M=src.eeg_diffusion.solospeech
CK=checkpoints/eeg_diffusion/solospeech
LOG=results/eeg_diffusion/solospeech/logs
mkdir -p "$LOG"
filt() { grep --line-buffered -v -i "warn\|WeightNorm\|torch.load"; }

if [ ! -f "$CK/drift_proposed/DONE" ]; then
  echo "$(date '+%F %T') 1/2 training drift_proposed (one-step drifting generator, init = proposed/best_sisdr.pt)"
  $PY -m $M.train --generator drift --cond e_ear_haz --run_id drift_proposed \
      --init $CK/proposed/best_sisdr.pt --resume auto 2>&1 | filt | tee -a "$LOG/train_drift_proposed.log" || exit 1
fi
echo "$(date '+%F %T') 2/2 train / val windows + latency (drift vs. proposed with DDIM)"
$PY -m $M.eval_splits --runs drift_proposed proposed --splits train val 2>&1 | filt | tee "$LOG/eval_drift.log"
echo "$(date '+%F %T') drift queue finished"
