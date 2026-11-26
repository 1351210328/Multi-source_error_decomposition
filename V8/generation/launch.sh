#!/usr/bin/env bash
set -euo pipefail
g="$(cd "$(dirname "$0")" && pwd)"
r="$(cd "$g/../.." && pwd)"
shard="$1";shards="$2";shift 2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${V8_ASSIGNED_GPU:-$((shard%4))}
export WORLD_GPU=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
worker="$g/runtime/$shard"
export XDG_CONFIG_HOME="$worker/config" XDG_DATA_HOME="$worker/data" XDG_CACHE_HOME="$worker/cache" TMPDIR="$worker/tmp"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$worker/portable"
# Two NUMA nodes have 72 physical cores and 144 logical CPUs on this host.
# Give each worker three physical cores plus their SMT siblings.
cpu_first=$((3*(shard%24)))
cpu_list="$cpu_first-$((cpu_first+2)),$((cpu_first+72))-$((cpu_first+74))"
exec nice -n 8 ionice -c 2 -n 6 taskset --cpu-list "$cpu_list" "$r/../isaac-sim/python.sh" "$g/native/generate_world.py" --portable-root "$worker/portable" --shard "$shard" --shards "$shards" --output "$g" --plan "$g/plan.jsonl" "$@"

