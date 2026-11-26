#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
lib=$(realpath ../isaac-sim/extscache/omni.usd.libs-*)
G=/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python
env PYTHONPATH="$lib" LD_LIBRARY_PATH="$lib/bin:$(realpath ../isaac-sim/kit):$(realpath ../isaac-sim/kit/kernel/plugins)" "$G" -Bu production/v019_geometry_checks/triangle_assets_more.py
exec "$G" -Bu production/v019_geometry_checks/triangle_check.py
