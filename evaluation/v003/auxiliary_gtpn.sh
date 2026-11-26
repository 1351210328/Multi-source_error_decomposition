#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
p=/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python
n=$1
for s in 17 29 41 53 67; do
 for r in UR5 R2700 R3100 R3330; do
  if [ "$r" = UR5 ]; then "$p" gtpn_ur5.py --seed "$s" --budget "$n" --run "gtpn_${n}_seed_$s"; else "$p" gtpn.py --robot "$r" --seed "$s" --budget "$n" --run "gtpn_${r}_${n}_seed_$s"; fi
 done
done
