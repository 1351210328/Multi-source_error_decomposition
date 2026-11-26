#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for s in 17 29 41; do
  candidate="runs/strict_growth_1200_v012_s${s}_paired"
  while [[ ! -f "$candidate/finished.json" ]]; do
    if grep -Fq "failure strict_growth_1200_v012_s$s paired" logs/dispatcher.log; then exit 3; fi
    sleep 10
  done
  if [[ ! -f "runs/v011_to_v012_s$s/summary.json" ]]; then bash ../../scripts/network_python compare_versions.py --reference ../v008/runs/strict_growth_1200_v011_s17 --proposal "$candidate" --output "runs/v011_to_v012_s$s"; fi
done
