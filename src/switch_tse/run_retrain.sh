#!/bin/bash
# Option 1 (refiner alone, current generator) then option 2 (stabilised generator -> new refiner cache -> refiner).
# cd src/switch_tse && tmux new -d -s retrain 'bash run_retrain.sh'
cd "$(dirname "$0")"; PY=../../.venv/bin/python; L=../../results/switch_tse/v2/retrain.log
export SWITCH_TSE_RF_LOSS=perc
{
echo "== option 1: longer refiner, heavier spectral loss, current generator ($(date))"
SWITCH_TSE_RF_LONG=1 $PY refiner.py && SWITCH_TSE_RF_LONG=1 $PY refiner.py --eval
echo "== option 2: generator retrain (EMA, cosine, lower LR, 40 epochs, score = SI-SDR + 20 STOI) ($(date))"
export SWITCH_TSE_MG_TAG=memgen2
$PY memgen.py && $PY memgen.py --eval
echo "== refiner on the new generator ($(date))"
$PY refiner.py --cache && $PY refiner.py && $PY refiner.py --eval
echo "== done ($(date))"
} 2>&1 | tee -a $L
