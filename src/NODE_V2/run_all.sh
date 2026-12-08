#!/usr/bin/env bash
# Full NODE_V2 comparison queue, resumable (finished stages and existing summaries are skipped):
#   tmux new -s nodev2 'bash src/NODE_V2/run_all.sh'      (from the project root)
# 1. stage 0 (masked forecasting) once per time branch
# 2. stage 1 (matching) x 3 seeds: conv (Encoder_NODE baseline), attn (proposal), attn_nopos (ablation)
# 3. stage 2 (switch branch + tracker) for conv/attn x {fs, spec} x 3 seeds
# 4. stage 3 (fusion probe on the mono mixture): attn+spec, conv+fs and the no-EEG probe, x 3 seeds
set -uo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../results/NODE_V2/logs
RES=../../results/NODE_V2
CK=../../checkpoints/NODE_V2
mkdir -p "$LOG"
SEEDS="0 1 2"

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

[ -f ../../cache/NODE_V2/audio64.npz ] || $PY -u data.py 2>&1 | tee -a "$LOG/data.log"

for t in conv attn attn_nopos; do
    train 0 "${t}_pre" --time "$t" || echo "!! ${t}_pre failed"
done
for t in conv attn attn_nopos; do
    for s in $SEEDS; do
        train 1 "${t}_s${s}" --time "$t" --seed "$s" --init "$CK/${t}_pre/stage0_best.pt" \
            && evaluate "${t}_s${s}" --no_audio
        $PY -u results.py > /dev/null
    done
done
for s in $SEEDS; do
    for t in conv attn; do
        for sw in fs spec; do
            train 2 "${t}_s${s}_${sw}" --time "$t" --switch "$sw" --seed "$s" --init "$CK/${t}_s${s}/stage1_best.pt" \
                && evaluate "${t}_s${s}_${sw}"
        done
    done
    $PY -u results.py > /dev/null
done
for s in $SEEDS; do
    train 3 "attn_s${s}_spec_probe" --time attn --switch spec --seed "$s" --init "$CK/attn_s${s}_spec/stage2_best.pt" \
        && evaluate "attn_s${s}_spec_probe" --no_audio
    train 3 "conv_s${s}_fs_probe" --time conv --switch fs --seed "$s" --init "$CK/conv_s${s}_fs/stage2_best.pt" \
        && evaluate "conv_s${s}_fs_probe" --no_audio
    train 3 "noeeg_s${s}_probe" --time conv --switch fs --probe_eeg 0 --seed "$s" --init "$CK/conv_s${s}_fs/stage2_best.pt" \
        && evaluate "noeeg_s${s}_probe" --no_audio --controls
    $PY -u results.py > /dev/null
done
$PY -u results.py
echo "################ $(date '+%F %T') queue finished"
