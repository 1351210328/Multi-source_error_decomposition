#!/usr/bin/env bash
set -eu
r="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$r"
s=snapshots/V7_adopted_20261121
d=rebuild_v7_20261121
date -Is
if test ! -f "$s/COMPLETE.json"; then
    printf 'archive check: '
    tail -1 "$s/provenance/verify.log" || true
else
    jq -c '{archive:.status,files:.project_results.all_files}' "$s/COMPLETE.json"
fi
echo "native accepted $(find "$d/generation/receipts" -maxdepth 1 -name '*.json' | wc -l)/4300; pending error reports $(find "$d/generation/errors" -maxdepth 1 -name '*.json' | wc -l)"
test ! -s "$d/generation/logs/resource_events.jsonl" || tail -1 "$d/generation/logs/resource_events.jsonl" | cut -c1-465
test ! -f "$d/audit/complete_validation.json" || jq -c '{rows:.all_rows,roles:.installs}' "$d/audit/complete_validation.json"
test ! -s "$d/training/pipeline.log" || tail -2 "$d/training/pipeline.log" | cut -c1-265
test ! -f "$d/training/COMPLETE.json" || jq -c '{checkpoint:.checkpoint_sha256,real_tasks}' "$d/training/COMPLETE.json"
test ! -d "$d/studies/cells" || echo "paired installs $(find "$d/studies/cells" -name '*.npz' | wc -l)/86"
test ! -f "$d/COMPLETE.json" || jq -c '{finished:.weights,raw_rows}' "$d/COMPLETE.json"

