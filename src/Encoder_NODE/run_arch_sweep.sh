#!/usr/bin/env bash
# EEG-encoder comparison, one job at a time: GRU (baseline) vs dilated convs (dconv) vs S4D state-space layers (ssm).
# Same front-end, initial state, losses and envelope speech input (the speech sweep's winner); cores are size-matched
# (~225-235 k parameters in total). Each new core gets its own stage 0 (EEG forecasting), as the GRU had, then
# stage 1 (EEG-speech matching) with two seeds; the seed range is the noise floor.
# Resumable: rerun the script; finished runs are skipped.
#   tmux new -s arch 'bash src/Encoder_NODE/run_arch_sweep.sh'      # from the project root
#   python results.py --sweep arch_                                 # table -> results/Encoder_NODE/sweep_arch.md
set -uo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../results/Encoder_NODE/logs
RES=../../results/Encoder_NODE
CK=../../checkpoints/Encoder_NODE
mkdir -p "$LOG"

evaluate() {   # name run core
    for split in val test; do
        [ -f "$RES/${split}_$1/summary.json" ] && continue
        $PY -u evaluate.py --core "$3" --run "$2" --stage 1 --speech env --split "$split" --no_audio \
            --tag "${split}_$1" 2>&1 | tee -a "$LOG/$1_eval.log"
    done
}

# baseline: the speech sweep's GRU + envelope runs (same init scheme), evaluated again under arch_ names
evaluate arch_gru_s0 sp_env_s0 gru
evaluate arch_gru_s1 sp_env_s1 gru

for core in dconv ssm; do
    echo "################ $(date '+%F %T') arch_${core}_pre (stage 0)"
    $PY -u train.py --stage 0 --core "$core" --speech env --run "arch_${core}_pre" 2>&1 \
        | tee -a "$LOG/arch_${core}_pre_stage0.log" || { echo "!! $core stage 0 failed"; continue; }
    for seed in 0 1; do
        name="arch_${core}_s${seed}"
        echo "################ $(date '+%F %T') $name"
        $PY -u train.py --stage 1 --core "$core" --speech env --seed "$seed" --run "$name" \
            --init "$CK/arch_${core}_pre/stage0_best.pt" 2>&1 | tee -a "$LOG/${name}_stage1.log" \
            || { echo "!! $name failed"; continue; }
        evaluate "$name" "$name" "$core"
        $PY -u results.py --sweep arch_ > /dev/null
    done
done
$PY -u results.py --sweep arch_
echo "################ $(date '+%F %T') sweep finished"
