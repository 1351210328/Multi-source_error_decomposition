#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
shard="$1"
export HOME="$root/production/home_canaryverify_$shard" TMPDIR="$root/production/tmp_canaryverify_$shard"
export XDG_CACHE_HOME="$root/production/cache_canaryverify_$shard" XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec ../isaac-sim/python.sh "$root/production/v013_verify/base_view.py" --portable-root "$root/production/portable_canaryverify_$shard" --shard "$shard" --shards 2
