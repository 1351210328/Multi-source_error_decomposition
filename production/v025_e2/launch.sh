#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
shard="$1"
shards="$2"
shift 2
export HOME="$root/production/home_e2_v25_$shard" TMPDIR="$root/production/tmp_e2_v25_$shard"
export XDG_CACHE_HOME="$root/production/cache_e2_v25_$shard" XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec ../isaac-sim/python.sh "$root/production/v025_e2/generate_plan.py" --portable-root "$root/production/portable_e2_v25_$shard" --shard "$shard" --shards "$shards" --output "$root/production/e2_v1/staging_$shard" --plan "$root/production/e2_v1/plans/scenes.jsonl" "$@"
