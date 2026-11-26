#!/bin/bash
set -euo pipefail
pairs=$(cd "$(dirname "$0")" && pwd); project=$(cd "$pairs/../../.." && pwd)
role=$1; rank=$2; workers=$3; gpu=$4
if [[ "$role" == fresh ]]; then
  data="$pairs/fresh"; code="$pairs/code/fresh"; plan="$data/plans/fresh_parents.jsonl"
else
  data="$pairs/native"; code="$pairs/code/variant"; plan="$data/plans/$role.jsonl"
fi
workspace="$pairs/runtime/${role}_${rank}"
mkdir -p "$workspace"/{home,cache,tmp,portable} "$data/staging_${role}_${rank}"
export HOME="$workspace/home" TMPDIR="$workspace/tmp" XDG_CACHE_HOME="$workspace/cache" XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config" PAIR_GPU="$gpu"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "$project/../isaac-sim/python.sh" "$code/generate_plan.py" --portable-root "$workspace/portable" --shard "$rank" --shards "$workers" --output "$data/staging_${role}_${rank}" --plan "$plan"

