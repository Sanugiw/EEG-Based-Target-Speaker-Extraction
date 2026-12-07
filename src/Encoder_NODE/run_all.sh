#!/usr/bin/env bash
# Full Encoder_NODE queue, one job at a time. Each run = stages 0-3, then evaluation on val and test.
# Resumable: rerun the script; finished stages are skipped, interrupted ones resume from last.pt.
#   tmux new -s encnode 'bash src/Encoder_NODE/run_all.sh'
# Runs (the best is chosen on VALIDATION gate accuracy by results.py; test is only reported):
#   cde_mel   the proposal: neural CDE + 28-band Mel
#   cde_env   same with band envelopes + onsets
#   gru_mel   ablation: GRU instead of the CDE
#   none_mel  ablation: conv front-end only
set -uo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../results/Encoder_NODE/logs
mkdir -p "$LOG"

run() {   # name core speech
    local name=$1 core=$2 speech=$3
    echo "################ $(date '+%F %T') run $name (core=$core speech=$speech)"
    if [ "$speech" = env ] && [ ! -f ../../cache/Encoder_NODE/env_feats.npz ]; then
        $PY -u data.py --speech env --skip_eeg 2>&1 | tee -a "$LOG/data_env.log" || return 1
    fi
    for s in 0 1 2 3; do
        echo "======== $(date '+%F %T') $name stage $s"
        $PY -u train.py --stage "$s" --core "$core" --speech "$speech" --run "$name" 2>&1 \
            | tee -a "$LOG/${name}_stage${s}.log" || { echo "!! $name stage $s failed"; return 1; }
    done
    for split in val test; do
        [ -f "../../results/Encoder_NODE/${split}_${name}/summary.json" ] && continue
        $PY -u evaluate.py --run "$name" --core "$core" --speech "$speech" --split "$split" \
            --tag "${split}_${name}" 2>&1 | tee -a "$LOG/${name}_eval.log"
    done
    $PY -u results.py 2>&1 | tail -20
}

run cde_mel cde mel
run gru_mel gru mel
run none_mel none mel
run cde_env cde env
echo "################ $(date '+%F %T') queue finished"
