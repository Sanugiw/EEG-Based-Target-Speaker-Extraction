#!/usr/bin/env bash
# Queue: wait for switch_tse training to finish, overfit check, then the proposed model and the trained ablations.
# Every step resumes (--resume auto) and finished runs (DONE file) are skipped, so rerunning this script continues.
#   tmux new -s solospeech 'bash src/eeg_diffusion/solospeech/run_all.sh'      (from the project root)
set -u
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
M=src.eeg_diffusion.solospeech
CK=checkpoints/eeg_diffusion/solospeech
LOG=results/eeg_diffusion/solospeech/logs
mkdir -p "$LOG"

switch_tse_running() {
  for p in $(pgrep -f "python train.py"); do
    readlink "/proc/$p/cwd" 2>/dev/null | grep -q "src/switch_tse$" && return 0
  done
  return 1
}
while switch_tse_running; do
  echo "$(date '+%F %T') waiting for switch_tse training to finish (one GPU job at a time)"; sleep 300
done
echo "$(date '+%F %T') GPU free of switch_tse; free memory: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"

filt() { grep --line-buffered -v -i "warn\|WeightNorm\|torch.load"; }

if [ ! -f "$CK/overfit8/DONE" ]; then
  echo "$(date '+%F %T') overfit check: 8 fixed train windows, 400 optimizer steps, raw weights"
  $PY -m $M.train --run_id overfit8 --overfit 8 --epochs 20 --steps_per_epoch 20 --batch_size 8 --val_every 10 \
      --resume none 2>&1 | filt | tee "$LOG/overfit8.log"
fi

for spec in "e_ear_haz proposed" "none noeeg" "e eeg_e" "e_ear eeg_e_ear" "oracle oracle_ecapa"; do
  set -- $spec
  cond=$1; run=$2
  if [ -f "$CK/$run/DONE" ]; then echo "$run done, skipped"; continue; fi
  echo "$(date '+%F %T') training $run (cond $cond)"
  $PY -m $M.train --cond "$cond" --run_id "$run" --resume auto 2>&1 | filt | tee -a "$LOG/train_$run.log"
done
echo "$(date '+%F %T') queue finished"
