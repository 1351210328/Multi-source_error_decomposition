#!/usr/bin/env bash
# Independent V8 training, resuming only completed epochs in this V8 corpus.
set -euo pipefail
t="$(cd -- "$(dirname -- "$0")" && pwd)"
v8="$(cd "$t/.." && pwd)"
root="$(cd "$v8/.." && pwd)"
cd "$root"
python="$v8/scripts/network_python"
exec 9>"$t/run.lock"
flock -n 9 || exit 0
if [[ -s "$t/COMPLETE.json" ]]; then exit 0; fi
wait_role() {
  local role="$1"
  echo "$(date -Is) Waiting for verified V8 $role installations"
  while [[ ! -s "$v8/generation/${role}_VERIFIED.json" || ! -s "$v8/generation/accepted_${role}.jsonl" ]]; do sleep 15; done
}
wait_role train
"$python" -m V8.training.check_protocol
if [[ ! -s "$t/train_prior.json" ]]; then "$python" -m V8.training.fit --prior-only; fi
echo "$(date -Is) Training from V8 state"
"$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=12 --module V8.training.fit --epochs 4
wait_role development
"$python" -m V8.training.evaluate --stage select --workers 32
for role in development calibration test heldout_model; do
  wait_role "$role"
  "$python" -m V8.training.evaluate --stage "$role" --workers 32
done
while [[ ! -s "$v8/generation/audit.json" || ! -s "$v8/generation/accepted.jsonl" ]]; do sleep 15; done
"$python" -m V8.training.finalize
echo "$(date -Is) Complete"
