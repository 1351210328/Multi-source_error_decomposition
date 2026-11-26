#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "$0")/../.." && pwd)
cd "$r"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
d=rebuild_v7_20261121
until [[ -s "$d/studies/receipt.json" ]]; do sleep 20; done
scripts/network_python "$d/studies/attribution_check.py"
scripts/network_python "$d/audit/publish.py"

