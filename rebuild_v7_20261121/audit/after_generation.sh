#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "$0")/../.." && pwd)
cd "$r"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
d=rebuild_v7_20261121
until [[ -s snapshots/V7_adopted_20261121/COMPLETE.json && $(find "$d/generation/receipts" -maxdepth 1 -name "*.json" | wc -l) -eq 4300 ]]; do sleep 30; done
scripts/network_python "$d/audit/check_corpus.py" --workers 10
until [[ -s "$d/training/COMPLETE.json" ]]; do sleep 30; done
scripts/network_python "$d/studies/run_panel.py" --workers 18
scripts/network_python "$d/studies/report.py"

