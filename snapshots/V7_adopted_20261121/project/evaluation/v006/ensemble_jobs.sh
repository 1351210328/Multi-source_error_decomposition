#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
p=/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python
offset="$1"
# Rotate four alternative init seeds relative to the support seed. The existing single
# same-seed model in evaluation/v003 supplies member five.
seeds=(17 29 41 53 67)
for r in UR5 R2700 R3100 R3330; do
for i in 0 1 2 3 4; do
    sup=${seeds[$i]}; init=${seeds[$(((i+offset)%5))]}
    name="${r}_n64_support${sup}_init${init}"
    if [ "$r" = UR5 ]; then
        "$p" gtpn_ur5.py --support-seed "$sup" --seed "$init" --budget 64 --epochs 300 --run "$name"
    else
        "$p" gtpn.py --robot "$r" --support-seed "$sup" --seed "$init" --budget 64 --epochs 300 --run "$name"
    fi
done
done
