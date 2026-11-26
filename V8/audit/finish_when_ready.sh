#!/usr/bin/env bash
set -euo pipefail
v="$(cd "$(dirname "$0")/.." && pwd)"; cd "$v/.."
exec 9>"$v/audit/release.lock"
flock -n 9 || exit 0
for input in generation/COMPLETE.json training/COMPLETE.json studies/COMPLETE.json external_m800/COMPLETE.json challenges/COMPLETE.json real/results/COMPLETE.json benchmarks/RESULTS.json archive/port_parity.json studies/RESULTS.md external_m800/RESULTS.md challenges/RESULTS.md; do
  while [[ ! -s "$v/$input" ]]; do sleep 15; done
done
"$v/scripts/network_python" -m V8.audit.release

