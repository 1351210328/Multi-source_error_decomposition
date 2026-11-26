#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "$0")" && pwd)"
cd "$s/../.."
exec 9>"$s/final_audit.lock";flock -n 9 || exit 0
while [[ ! -s "$s/CLUSTER_INTERVALS.json" || ! -s V8/challenges/COMPLETE.json || ! -s V8/external_m800/COMPLETE.json ]];do sleep 15;done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 V8/scripts/network_python -m V8.studies.certify
