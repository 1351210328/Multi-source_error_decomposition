#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "$0")" && pwd)"
cd "$s/../.."
exec 9>"$s/cluster.lock";flock -n 9 || exit 0
while [[ ! -s "$s/COMPLETE.json" ]];do sleep 20;done
if [[ ! -s "$s/CLUSTER_INTERVALS.json" ]];then OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 V8/scripts/network_python -m V8.studies.independent_inference;fi
