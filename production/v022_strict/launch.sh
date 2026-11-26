#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
shard="$1"
shards="$2"
shift 2
export HOME="$root/production/home_strict22_$shard" TMPDIR="$root/production/tmp_strict22_$shard"
export XDG_CACHE_HOME="$root/production/cache_strict22_$shard" XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec ../isaac-sim/python.sh "$root/production/v022_strict/generate_plan.py" --portable-root "$root/production/portable_strict22_$shard" --shard "$shard" --shards "$shards" --output "$root/production/strict_v1/staging_$shard" --plan "$root/production/strict_v1/plans/qualified_standard4300.jsonl" "$@"
