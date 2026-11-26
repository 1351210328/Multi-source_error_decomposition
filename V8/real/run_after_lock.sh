#!/usr/bin/env bash
set -euo pipefail
d="$(cd "$(dirname "$0")" && pwd)"; v="$(cd "$d/.." && pwd)"
cd "$v/.."
exec 9>"$d/driver.lock"
flock -n 9 || exit 0
until [[ -s "$v/training/release.json" && -s "$d/manifest.json" ]]; do sleep 15; done
if [[ ! -s "$d/results/COMPLETE.json" ]]; then "$v/scripts/network_python" -m V8.real.evaluate --workers 12; fi

