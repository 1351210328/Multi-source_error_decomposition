#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
for seed in 17 29 41 53 67; do
  ~/anaconda3/bin/python gtpn.py --seed "$seed" --budget 64 --epochs 300 --run "gtpn_64_seed_$seed"
done
