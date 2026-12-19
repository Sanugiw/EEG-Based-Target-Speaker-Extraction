#!/bin/sh
# waits for val_loop.py (val, then test) to finish, then: wrong-memory cache -> refiner fine-tune -> apply -> gate tuning
PY=../../../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
while [ ! -f ../cache/tse/loop_test.npz ]; do sleep 30; done
sleep 20
$PY refiner_ft.py --cache      > ../results/closed_loop/refiner_ft_cache.log 2>&1
$PY refiner_ft.py              > ../results/closed_loop/refiner_ft_train.log 2>&1
$PY refiner_ft.py --apply      > ../results/closed_loop/refiner_ft_apply.log 2>&1
$PY gate_tune.py               > ../results/closed_loop/gate_tune.log 2>&1
echo done > ../results/closed_loop/pipeline_done
