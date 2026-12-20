#!/usr/bin/env bash
# EEG-MarkovFlow: train with the EEG cue from the start (no true-side stage), regularised, then evaluate val + test.
#   tmux new -s markovflow 'bash src/eeg_diffusion/markovflow/run.sh'     (resumable: rerun)
set -u
set -o pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
D=src.eeg_diffusion.direct_eeg_flow
CFG=src/eeg_diffusion/markovflow/config_v.yaml
LOG=results/eeg_diffusion/markovflow/logs
mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
filt() { grep --line-buffered -v -i "warn\|WeightNorm\|weight_norm\|torch.load\|model_dict"; }
echo "$(date '+%F %T') 1/2 train markovflow (EEG cue)"
$PY -m $D.train --config $CFG --run_id eeg_v --resume auto 2>&1 | filt | tee -a "$LOG/train_eeg_v.log"
echo "$(date '+%F %T') 2/2 evaluate (folded model)"
for s in val test; do
  $PY -m $D.evaluate --ckpt_root checkpoints/eeg_diffusion/markovflow --run_id eeg_v --split $s --allow_test \
      --continuous 2>&1 | filt | tee -a "$LOG/eval_eeg_v.log"
done
echo "$(date '+%F %T') markovflow queue finished"
