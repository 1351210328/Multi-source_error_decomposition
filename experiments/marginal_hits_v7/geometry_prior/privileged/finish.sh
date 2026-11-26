#!/usr/bin/env bash
set -euo pipefail
D=experiments/marginal_hits_v7/geometry_prior/privileged
while ! rg -q '^done 3013$' "$D/samples.log"; do
  if rg -q 'Traceback|BrokenProcessPool' "$D/samples.log"; then exit 2; fi
  sleep 4
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 scripts/network_python "$D/train_head.py" > "$D/training.log" 2>&1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 scripts/network_python "$D/eval_head.py" > "$D/development.log" 2>&1
