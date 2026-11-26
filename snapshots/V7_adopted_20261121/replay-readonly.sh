#!/usr/bin/env bash
set -euo pipefail
snap="$(cd -- "$(dirname -- "$0")" && pwd)"
origin="$(cat "$snap/provenance/original_project_path.txt")"
assets="$(cd -- "$(dirname "$origin")/isaac-sim-assets" && pwd)"
kitmdl="$(cd -- "$(dirname "$origin")/isaac-sim/kit/mdl" && pwd)"
exec bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --ro-bind "$snap/isaac-sim-assets" "$assets" --ro-bind "$snap/runtime/isaac-sim/kit/mdl" "$kitmdl" --ro-bind "$snap/project" "$origin" --tmpfs "$origin/tmp" --tmpfs "$origin/cache" --chdir "$origin" -- "$@"
