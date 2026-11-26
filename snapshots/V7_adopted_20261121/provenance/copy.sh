#!/usr/bin/env bash
set -euo pipefail
B=snapshots/V7_adopted_20261121
stages=(audit deployment evaluation inference manifests milestones reports runs scripts sources versions logs production README.md)
while read -r x; do stages+=("${x%/}"); done < "$B/provenance/experiment_roots.txt"
rsync -aLR --no-group --no-owner --filter="merge $B/provenance/project_filters.txt" "${stages[@]}" "$B/project/"
date -Is > "$B/provenance/project_copy_complete"
