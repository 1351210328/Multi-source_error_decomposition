#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
export HOME="$root/production/home" TMPDIR="$root/production/tmp"
export XDG_CACHE_HOME="$root/production/cache" XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec ../isaac-sim/python.sh "$root/production/v002/generate_plan.py" --portable-root "$root/production/portable" --output "$root/production/staging" --plan "$root/sources/03_数据与实验/机械臂资产扩展/plans/pilot_430/scenes.jsonl"
