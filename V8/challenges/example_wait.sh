#!/usr/bin/env bash
set -eu
p="$(cd "$(dirname "$0")" && pwd)"
cd "$p/../.."
while [[ ! -s "$p/COMPLETE.json" ]];do sleep 10;done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 V8/scripts/network_python -m V8.challenges.active_example
