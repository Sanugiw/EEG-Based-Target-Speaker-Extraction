#!/usr/bin/env bash
# wav2vec variant: speech encoders = XLSR-53 layer 12, decoder = trained bridge + frozen DAC; everything else as `proposed`.
#   tmux new -s solospeech_w2v 'bash src/eeg_diffusion/solospeech/run_w2v.sh'      (from the project root)
# Resumable: the bridge is skipped once trained, training resumes from last.pt, finished steps are skipped.
set -u
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
M=src.eeg_diffusion.solospeech
CK=checkpoints/eeg_diffusion/solospeech
LOG=results/eeg_diffusion/solospeech/logs
mkdir -p "$LOG"
filt() { grep --line-buffered -v -i "warn\|WeightNorm\|torch.load\|weights of\|newly initialized\|TRAIN this model"; }
set -o pipefail

echo "$(date '+%F %T') 1/5 bridge (w2v -> DAC latent), ceiling, w2v latent stats"
$PY -m $M.w2v 2>&1 | filt | tee -a "$LOG/w2v_bridge.log" || exit 1

if [ ! -f "$CK/w2v_smoke/DONE" ]; then
  echo "$(date '+%F %T') 2/5 smoke test of the w2v trainer"
  $PY -m $M.train --speech w2v --run_id w2v_smoke --smoke --resume none 2>&1 | filt | tee "$LOG/w2v_smoke.log" || exit 1
fi

if [ ! -f "$CK/w2v_proposed/DONE" ]; then
  echo "$(date '+%F %T') 3/5 training w2v_proposed (cond e_ear_haz, all settings as proposed)"
  $PY -m $M.train --speech w2v --cond e_ear_haz --run_id w2v_proposed --resume auto 2>&1 | filt \
      | tee -a "$LOG/train_w2v_proposed.log" || exit 1
fi

echo "$(date '+%F %T') 4/5 train / val windows + latency"
$PY -m $M.eval_splits --runs w2v_proposed --splits train val 2>&1 | filt | tee "$LOG/eval_w2v.log"

echo "$(date '+%F %T') 5/5 latent / diffusion figures"
$PY -m $M.visualize --run w2v_proposed 2>&1 | filt | tail -3
echo "$(date '+%F %T') w2v queue finished"
