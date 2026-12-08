#!/usr/bin/env bash
# Side-blind vs side-aware encoder (table F of results.py), resumable:
#   tmux new -s nodeside 'bash src/NODE_V2/run_side.sh'      (from the project root)
# 1. re-score the side-blind conv_s*_fs runs on test with the new controls (far from key presses, no frontal)
# 2. convside_s*: stage 1 (matching + ear head, no mirror / stream-swap augmentation) from conv_pre stage 0
# 3. convside_s*_fs: stage 2 (tracker uses margin + ear evidence)
set -uo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../results/NODE_V2/logs
RES=../../results/NODE_V2
CK=../../checkpoints/NODE_V2
mkdir -p "$LOG"

evaluate() {   # run [extra args]
    local run=$1; shift
    for split in val test; do
        [ -f "$RES/${split}_${run}/summary.json" ] && continue
        $PY -u evaluate.py --run "$run" --split "$split" "$@" 2>&1 | tee -a "$LOG/${run}_eval.log"
    done
}
train() {      # stage run [train args]
    local st=$1 run=$2; shift 2
    echo "################ $(date '+%F %T') stage $st $run"
    $PY -u train.py --stage "$st" --run "$run" "$@" 2>&1 | tee -a "$LOG/${run}_stage${st}.log"
}

for s in 0 1 2; do
    if ! grep -q gate_tracker_far "$RES/test_conv_s${s}_fs/summary.json" 2>/dev/null; then
        echo "################ $(date '+%F %T') re-score conv_s${s}_fs"
        $PY -u evaluate.py --run "conv_s${s}_fs" --split test 2>&1 | tee -a "$LOG/conv_s${s}_fs_eval.log"
    fi
done
for s in 0 1 2; do
    train 1 "convside_s${s}" --time conv --side aware --seed "$s" --init "$CK/conv_pre/stage0_best.pt" \
        && evaluate "convside_s${s}" --no_audio
    train 2 "convside_s${s}_fs" --time conv --switch fs --side aware --seed "$s" \
        --init "$CK/convside_s${s}/stage1_best.pt" && evaluate "convside_s${s}_fs"
    $PY -u results.py > /dev/null
done
$PY -u results.py
echo "################ $(date '+%F %T') side queue finished"
