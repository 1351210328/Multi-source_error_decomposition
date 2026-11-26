#!/usr/bin/env bash
set -euo pipefail
where="$(cd "$1" && pwd)"
action="$2"
genplan="${3:-$where/plan.jsonl}"
t="$where/runtime/$action"
mkdir -p "$t"/{config,data,cache,tmp,portable}
export XDG_CONFIG_HOME="$t/config" XDG_DATA_HOME="$t/data" XDG_CACHE_HOME="$t/cache" TMPDIR="$t/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${V8_CHALLENGE_GPU:-1}" WORLD_GPU=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
project="$(cd "$where/../.." && pwd)"
isaac="$project/../isaac-sim/python.sh"
if [[ "$action" == qualify ]];then
  exec nice -n 8 taskset -c 42-44,114-116 "$isaac" "$where/qualification/qualify.py" --portable-root "$t/portable"
fi
exec nice -n 8 taskset -c 42-44,114-116 "$isaac" "$where/native/generate_world.py" --portable-root "$t/portable" --shard 0 --shards 1 --output "$where/generated" --plan "$genplan"
