#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
r="${1:?missing trained run basename}"
if [[ "$r" != +([a-zA-Z0-9_-]) ]]; then exit 2; fi
path="../../runs/$r";out="../v003/runs/${r}_dev"
p=/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for ((i=0; i<360; i++)); do [[ ! -f "$path/finished.json" ]] || break; sleep 5; done
[[ -f "$path/finished.json" ]]
"$p" ../v003/score_frozen.py --model-dir "$path/code" --checkpoint "$path/best.pt" --output "$out"
"$p" ../v003/paired.py --candidate "$out" --output "$out/paired_ur5.json"
