#!/bin/bash
# Refine step after the v2 run ("v2 finished" in results/switch_tse/v2/run_v2.log). The user's solospeech queue
# (src/eeg_diffusion/solospeech/run_all.sh) goes next: it is launched in its tmux session as soon as the refine
# TRAINING ends (the evaluations below are light), or on exit if this script fails earlier, so it never waits forever.
#   1. fine-tune the v2 generator with the waveform loss (train.py --stage refine -> refine_best.pt, which starts as a
#      copy of best.pt, so it is never worse on validation)
#   2. on the VALIDATION stimuli (clean mode): Euler steps (8 / 16 / 32) and post-filter power (1 / 2), at w = 1
#   3. test: clean mode and the closed loop with the chosen steps and post-filter power
cd "$(dirname "$0")"
PY=../../.venv/bin/python
OUT=../../results/switch_tse/v2
log() { echo "$(date '+%F %T') $*"; }
SOLO_STARTED=0
start_solospeech() {
  [ "$SOLO_STARTED" = 1 ] && return
  SOLO_STARTED=1
  tmux send-keys -t solospeech "bash /home/sanugi/projects/AASD_Transformer/src/eeg_diffusion/solospeech/run_all.sh" Enter \
    && log "launched the solospeech queue"
}
trap start_solospeech EXIT
until grep -q "v2 finished" $OUT/run_v2.log 2>/dev/null; do
  if ! pgrep -f "bash run_v2.sh" >/dev/null; then log "the v2 run ended without finishing: not refining"; exit 1; fi
  log "waiting for the v2 run to finish"; sleep 300
done
set -eo pipefail
log "starting refine"
$PY train.py --stage refine
start_solospeech
[ -f $OUT/val_clean_refine_best.json ] || $PY evaluate.py --mode clean --split val --gen refine_best.pt
read STEPS PF < <($PY - <<'PYEOF'
import json
r = json.load(open("../../results/switch_tse/v2/val_clean_refine_best.json"))
best = max((v["si_sdr"], k) for k, v in r.items() if k.startswith("w=1,"))[1]   # e.g. "w=1, steps=8, pf=1"
steps = int(best.split("steps=")[1].split(",")[0]); pf = best.split("pf=")[1]
print(steps, 1.0 if pf == "none" else float(pf))
PYEOF
)
log "chosen on validation: $STEPS Euler steps, post-filter power $PF"
[ -f $OUT/test_clean_refine_best.json ] || $PY evaluate.py --mode clean --split test --gen refine_best.pt --steps $STEPS
[ -f $OUT/test_loop_refine_best.json ] || $PY evaluate.py --mode loop --gen refine_best.pt --steps $STEPS --pf_power $PF
log "refine finished"
