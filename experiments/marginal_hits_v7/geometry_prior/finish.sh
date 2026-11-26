#!/usr/bin/env bash
set -euo pipefail
D=experiments/marginal_hits_v7/geometry_prior
while ! rg -q '^complete 5611$' "$D/collect.log"; do
  if rg -q 'Traceback|BrokenProcessPool' "$D/collect.log"; then exit 2; fi
  sleep 4
done
CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 scripts/network_python "$D/fit.py" > "$D/fit.log" 2>&1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 scripts/network_python "$D/export.py" > "$D/export.log" 2>&1
