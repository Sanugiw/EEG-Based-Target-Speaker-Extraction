#!/usr/bin/env bash
# Speech-encoder comparison (clean talker streams), one job at a time. GRU core, stage 1 (EEG-speech matching) only,
# every run starts from gru_mel's stage-0 encoder, so only the speech input differs. Two seeds per variant: the seed
# range is the noise floor. Resumable: rerun the script; finished runs are skipped.
#   tmux new -s speech 'bash src/Encoder_NODE/run_speech_sweep.sh'      # from the project root
#   python results.py --sweep sp_                                       # table -> results/Encoder_NODE/sweep_sp.md
# Variants: mel (28-band log-Mel, seed 0 = the existing gru_mel stage 1), env (8 band envelopes + onsets),
#           w2v<L> (wav2vec 2.0 XLSR-53 layer L, PCA 64; python speech_w2v.py builds them)
# ~10-15 min per run on the 3090; first seeds of every variant come first (~1 h), second seeds after (~1 h).
set -uo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../results/Encoder_NODE/logs
RES=../../results/Encoder_NODE
INIT=../../checkpoints/Encoder_NODE/gru_mel/stage0_best.pt
mkdir -p "$LOG"

evaluate() {   # name run speech
    for split in val test; do
        [ -f "$RES/${split}_$1/summary.json" ] && continue
        $PY -u evaluate.py --core gru --run "$2" --stage 1 --speech "$3" --split "$split" --no_audio \
            --tag "${split}_$1" 2>&1 | tee -a "$LOG/$1_eval.log"
    done
}

run() {   # speech seed
    local name="sp_$1_s$2"
    echo "################ $(date '+%F %T') $name"
    [ -f "../../cache/Encoder_NODE/speech_$1.npz" ] || [ "$1" = mel ] || [ "$1" = env ] \
        || $PY -u speech_w2v.py 2>&1 | tee -a "$LOG/speech_w2v.log"
    $PY -u train.py --stage 1 --core gru --speech "$1" --seed "$2" --run "$name" --init "$INIT" 2>&1 \
        | tee -a "$LOG/${name}_stage1.log" || { echo "!! $name failed"; return 1; }
    evaluate "$name" "$name" "$1"
    $PY -u results.py --sweep sp_ > /dev/null
}

evaluate sp_mel_s0 gru_mel mel          # existing run: gru_mel stage 1 = mel, seed 0, same init
# envw2v14 = envelopes (16) + first 16 PCA components of w2v14: does wav2vec add anything beyond the envelope?
#            (python speech_w2v.py --concat env:16 w2v14:16 --name envw2v14; layer 14 chosen on val)
[ -f ../../cache/Encoder_NODE/speech_envw2v14.npz ] \
    || $PY -u speech_w2v.py --concat env:16 w2v14:16 --name envw2v14 2>&1 | tee -a "$LOG/speech_w2v.log"
for v in "mel 1" "env 0" "w2v14 0" "w2v10 0" "w2v6 0" "w2v18 0" "env 1" "w2v14 1" "w2v10 1" "w2v6 1" "w2v18 1" \
         "envw2v14 0" "envw2v14 1"; do
    run $v
done
$PY -u results.py --sweep sp_
echo "################ $(date '+%F %T') sweep finished"
