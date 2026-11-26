#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
for seed in 17 29 41 53 67; do
  for robot in R2700 R3100 R3330; do
    ~/anaconda3/bin/python gtpn.py --robot "$robot" --seed "$seed" --budget 64 --epochs 300 --run "gtpn_${robot}_64_seed_$seed"
  done
done
