#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
shard="$1"
export HOME="$root/production/home_repair_$shard" TMPDIR="$root/production/tmp_repair_$shard"
export XDG_CACHE_HOME="$root/production/cache_repair_$shard" XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec ../isaac-sim/python.sh "$root/production/v009_repair/generate_plan.py" --portable-root "$root/production/portable_repair_$shard" --shard "$shard" --shards 2 --output "$root/production/staging_repair_$shard" --plan "$root/sources/03_数据与实验/机械臂资产扩展/plans/pilot_430/scenes.jsonl"
