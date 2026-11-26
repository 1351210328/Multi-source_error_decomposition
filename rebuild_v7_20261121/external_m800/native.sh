#!/usr/bin/env bash
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(cd "$HERE/../.." && pwd)"
[[ -s "$HERE/../training/COMPLETE.json" && -s "$HERE/../studies/receipt.json" ]]
export WORLD_GPU="${M800_GPU:-0}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
worker="$HERE/runtime"
export XDG_CONFIG_HOME="$worker/config" XDG_DATA_HOME="$worker/data" XDG_CACHE_HOME="$worker/cache" TMPDIR="$worker/tmp"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$worker/portable" "$HERE/generated"
if [[ "$1" = qualify ]]; then
  exec "$PROJECT/../isaac-sim/python.sh" "$HERE/qualification/qualify.py" --portable-root "$worker/portable"
elif [[ "$1" = generate ]]; then
  [[ -s "$HERE/qualification/PASSED.json" ]]
  exec "$PROJECT/../isaac-sim/python.sh" "$HERE/native/generate_world.py" --portable-root "$worker/portable" --shard 0 --shards 1 --output "$HERE/generated" --plan "$HERE/plan.jsonl"
else
  exit 2
fi
