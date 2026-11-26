#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for ((i=0;i<720;i++));do
 if [[ -e ../v003/runs/strict1_clean_v006_joint_s41_adaptation/finished.json && -e ../v003/runs/strict1_clean_v006_fixed_s41_adaptation/finished.json ]]; then break; fi
 sleep 5
done
bash ../../scripts/network_python build_e3_report.py --runs strict1_clean_v006_joint_s41 strict1_clean_v006_fixed_s41 --output ../reports/e3_clean_v006
