#!/usr/bin/env bash
set -eu
s=experiments/marginal_hits_v7/consensus
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while ! grep -q '^Finished train 3013$' "$s/train_extract.log"; do
    if ! kill -0 "$(cat "$s/train_extract.pid")" 2>/dev/null; then exit 1; fi
    sleep 4
done
scripts/network_python "$s/fit.py" > "$s/fit.log" 2>&1
scripts/network_python "$s/extract.py" development --workers 36 > "$s/development_extract.log" 2>&1
scripts/network_python "$s/score.py" > "$s/development.log" 2>&1
scripts/network_python "$s/verify.py" > "$s/verify.log" 2>&1

