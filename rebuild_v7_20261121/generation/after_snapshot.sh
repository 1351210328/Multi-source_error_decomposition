#!/usr/bin/env bash
set -euo pipefail
g="$(cd "$(dirname "$0")" && pwd)"
r="$(cd "$g/../.." && pwd)"
record="$r/snapshots/V7_adopted_20261121/COMPLETE.json"
while [[ ! -s "$record" || ! -s "$g/logs/world_datum_pilot.json" ]]; do sleep 15; done
cd "$r"
jq -e 'type=="object" and length>0' "$record" >/dev/null
sha256sum "$record" > "$g/logs/predecessor_snapshot.sha256"
exec bash "$g/dispatch.sh" 24

