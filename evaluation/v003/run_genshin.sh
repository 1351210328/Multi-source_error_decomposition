#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python
kind="$1"
for seed in 17 29 41 53 67; do
  case "$kind" in
    ur) "$PY" gtpn_ur5.py --seed "$seed" --budget 64 --run "gtpn_64_seed_$seed" ;;
    full) "$PY" gtpn_ur5.py --seed "$seed" --budget 0 --run "gtpn_full_seed_$seed" ;;
    kuka) for r in R2700 R3100 R3330; do "$PY" gtpn.py --robot "$r" --seed "$seed" --budget 64 --run "gtpn_${r}_64_seed_$seed"; done ;;
  esac
done
