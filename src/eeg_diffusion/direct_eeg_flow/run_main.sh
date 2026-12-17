#!/usr/bin/env bash
# Full training of the direct EEG flow (resumable: rerun the same command), then validation and streaming.
#   tmux new -s direct_flow 'bash src/eeg_diffusion/direct_eeg_flow/run_main.sh'
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
RUN=${RUN:-main}
LOG=results/eeg_diffusion/direct_eeg_flow/logs
mkdir -p "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -m src.eeg_diffusion.direct_eeg_flow.train --run_id "$RUN" --resume auto "$@" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOG/train_$RUN.log"
$PY -m src.eeg_diffusion.direct_eeg_flow.evaluate --run_id "$RUN" --continuous 2>&1 | tee -a "$LOG/eval_$RUN.log"
$PY -m src.eeg_diffusion.direct_eeg_flow.stream --run_id "$RUN" 2>&1 | tee -a "$LOG/stream_$RUN.log"
