#!/usr/bin/env bash
# DiffSpEx OUVE score SDE in place of DDIM; DAC, NODE_V2, conditioner and uDiT as in `proposed`, initialised from it.
# Regularised: uDiT dropout 0.1, EEG-condition dropout 0.05 + noise 0.1, weight decay 0.05, EMA, early stopping.
#   tmux new -s solospeech_sde 'bash src/eeg_diffusion/solospeech/run_sde.sh'      (from the project root)
set -u
set -o pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
M=src.eeg_diffusion.solospeech
CK=checkpoints/eeg_diffusion/solospeech
LOG=results/eeg_diffusion/solospeech/logs
mkdir -p "$LOG"
filt() { grep --line-buffered -v -i "warn\|WeightNorm\|torch.load"; }
if [ ! -f "$CK/sde_proposed/DONE" ]; then
  echo "$(date '+%F %T') 1/2 training sde_proposed (DiffSpEx OUVE SDE, init = proposed/best_sisdr.pt)"
  $PY -m $M.train --generator sde --regularize --cond e_ear_haz --run_id sde_proposed \
      --init $CK/proposed/best_sisdr.pt --resume auto 2>&1 | filt | tee -a "$LOG/train_sde_proposed.log" || exit 1
fi
echo "$(date '+%F %T') 2/2 val / test windows + latency (30 PC steps)"
$PY -m $M.eval_splits --runs sde_proposed --splits val test --steps 30 2>&1 | filt | tee "$LOG/eval_sde.log"
echo "$(date '+%F %T') sde queue finished"
