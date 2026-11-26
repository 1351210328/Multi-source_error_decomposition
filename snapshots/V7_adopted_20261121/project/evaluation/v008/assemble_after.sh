#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for ((i=0;i<720;i++));do [[ ! -e runs/strict_growth_1200_v011_s17/finished.json ]] || break; sleep 5; done
test -e runs/strict_growth_1200_v011_s17/finished.json
bash ../../scripts/network_python compare.py --v009 runs/retry1/strict_growth_1200_v009_s17 --v011 runs/strict_growth_1200_v011_s17 --output runs/v009_v011_comparison
