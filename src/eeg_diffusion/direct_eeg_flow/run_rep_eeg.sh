#!/usr/bin/env bash
# EEG run first (lr 5e-5, early stopping after 5 checks: the ceiling run drifted after epoch 16 at lr 1e-4), then evaluation.
# High-SI-SDR queue: FastViT-style train-time overparameterization (rep.py, folded for testing), SI-SDR loss weight
# 0.5, regularised recipe. 1) ceiling run with the true attended side as the cue, 2) the EEG run, 3) evaluation.
#   tmux new -s direct_flow_rep 'bash src/eeg_diffusion/direct_eeg_flow/run_rep.sh'   (resumable: rerun)
set -u
set -o pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
M=src.eeg_diffusion.direct_eeg_flow
CK=checkpoints/eeg_diffusion/direct_eeg_flow
LOG=results/eeg_diffusion/direct_eeg_flow/logs
mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
filt() { grep --line-buffered -v -i "warn\|WeightNorm\|weight_norm\|torch.load\|model_dict"; }
COMMON="--regularize --rep --w_sisdr 0.5 --lr 1e-4 --w_endpoint 2.0 --resume auto"
echo "$(date '+%F %T') 2/3 EEG run rep"
$PY -m $M.train --run_id rep $COMMON --lr 5e-5 --patience 5 2>&1 | filt | tee -a "$LOG/train_rep.log"
echo "$(date '+%F %T') 3/3 evaluation (folded model) + streaming"
for s in val test; do
  $PY -m $M.evaluate --run_id rep --split $s --allow_test --continuous 2>&1 | filt | tee -a "$LOG/eval_rep.log"
done
$PY -m $M.stream --run_id rep 2>&1 | filt | tee -a "$LOG/stream_rep.log"
echo "$(date '+%F %T') ceiling run rep_oracle stopped at epoch 20 (best epoch 16); evaluating"
for s in val test; do
  $PY -m $M.evaluate --run_id rep_oracle --split $s --allow_test --conditions real none 2>&1 | filt | tee -a "$LOG/eval_rep_oracle.log"
done
echo "$(date '+%F %T') rep queue finished"
