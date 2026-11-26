#!/usr/bin/env bash
set -euo pipefail
g="$(cd "$(dirname "$0")" && pwd)"
r="$(cd "$g/../.." && pwd)"
cd "$r"
mkdir -p "$g/logs"
exec 9>"$g/dispatcher.lock"
flock -n 9 || { echo "An active dispatcher exists"; exit 2; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scripts/network_python "$g/adaptive_dispatch.py"
scripts/network_python "$g/audit_dataset.py"

