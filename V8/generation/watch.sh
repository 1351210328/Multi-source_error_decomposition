#!/usr/bin/env bash
# Only start this experiment's own services when they have exited without a final certificate.
set -euo pipefail
h=$(cd "$(dirname "$0")" && pwd)
exec 8>"$h/watch.lock"
flock -n 8 || exit 0
while [[ ! -s "$h/COMPLETE.json" ]];do
 if ! bash "$h/run.sh";then echo "Recovery entry failed at $(date -Is)";fi
 sleep 35
done

