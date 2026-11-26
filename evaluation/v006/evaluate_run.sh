#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run="${1:?Specify registered neural run basename}"
if [[ "$run" != +([a-zA-Z0-9_-]) ]]; then exit 2; fi
path="../../runs/$run"
p=/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for ((i=0; i<360; i++)); do
 if [[ -f "$path/finished.json" && -f "$path/best.pt" ]]; then break; fi
 sleep 5
done
if [[ ! -f "$path/finished.json" || ! -f "$path/best.pt" ]]; then echo "Training has not produced a finished validation-selected state" >&2; exit 3; fi
dest="../v003/runs/${run}_dev"
"$p" ../v003/score_frozen.py --model-dir "$path/code" --checkpoint "$path/best.pt" --output "$dest"
"$p" ../v003/paired.py --candidate "$dest" --output "$dest/paired_ur5.json"
"$p" adaptation_comparison.py --model-dir "$path/code" --checkpoint "$path/best.pt" --output "../v003/runs/${run}_adaptation"
