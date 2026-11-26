#!/usr/bin/env bash
set -euo pipefail
t="$(cd "$(dirname "$0")" && pwd)"
p="$(cd "$t/.." && pwd)"
root="$(cd "$p/.." && pwd)"
cd "$root"
exec 9>"$t/run.lock"
flock -n 9 || exit 0
[[ ! -e "$t/COMPLETE.json" ]] || exit 0
while [[ ! -s "$root/snapshots/V7_adopted_20261121/COMPLETE.json" || ! -s "$p/audit/complete_validation.json" ]]; do sleep 30; done
scripts/network_python - <<'PY'
from rebuild_v7_20261121.training import data
report=data.read(data.R/'audit/complete_validation.json')
plan=data.plans()
assert len(plan)==4300 and len(list((data.G/'receipts').glob('*.json')))==4300
print('Full corpus audit', report.get('installs'),report.get('rows'),flush=True)
if sum(report['installs'].values())!=4300:raise ValueError('Incomplete native audit')
PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scripts/network_python -m rebuild_v7_20261121.training.fit --prior-only
scripts/network_python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=12 --module rebuild_v7_20261121.training.fit --epochs 4
scripts/network_python -m rebuild_v7_20261121.training.evaluate --workers 32
scripts/network_python -m rebuild_v7_20261121.training.real_eval --workers 12
scripts/network_python -m rebuild_v7_20261121.training.report

