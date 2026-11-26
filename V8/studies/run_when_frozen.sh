#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
V="$(cd "$HERE/.." && pwd)"
cd "$V/.."
exec 9>"$HERE/runner.lock"
flock -n 9 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
while [[ ! -s "$V/training/release.json" || ! -s "$V/training/best.pt" ]]; do sleep 15;done
for pair in "external_m800 4" "challenges 9" "studies 12";do
    read -r which workers <<< "$pair"
    if [[ "$which" == studies ]];then
        while [[ ! -s "$V/generation/test_VERIFIED.json" || ! -s "$V/generation/heldout_model_VERIFIED.json" ]];do sleep 15;done
    fi
    mkdir -p "$V/$which/logs"
    echo "$(date -Is) started $which"
    nice -n 8 "$V/scripts/network_python" -m V8.studies.score "$which" --workers "$workers" >"$V/$which/logs/forward_scores.log" 2>&1
    echo "$(date -Is) finished $which"
done
