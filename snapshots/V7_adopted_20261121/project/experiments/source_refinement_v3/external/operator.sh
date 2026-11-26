#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pyrun() { scripts/network_python -B "$here/$1.py" "${@:2}"; }
# An operator holding this lock may be restarted to resume finished cells after infrastructure failures.
exec 9>"$here/operator.lock"
flock -n 9
if test -f "$here/complete.json"; then
    pyrun agreement verify
    exit 0
fi
pyrun agreement verify
printf '%s external protocol frozen; waiting for internal selection and blind evaluation\n' "$(date -Is)"
while ! test -s "$here/../selection/locked.json" || ! test -s "$here/../selection/external_unlock.json"; do
    sleep 30
done
pyrun agreement admit
pyrun final_interface
pyrun gtpn_external formal --workers 6 >"$here/formal_gtpn.log" 2>&1 &
gtpn_pid=$!
pyrun mass_completion formal --workers 4 >"$here/formal_mass.log" 2>&1 &
mass_pid=$!
pyrun score_external formal --workers 12 >"$here/formal_scores.log" 2>&1 &
model_pid=$!
bad=0
wait "$gtpn_pid" || bad=1
wait "$mass_pid" || bad=1
wait "$model_pid" || bad=1
if test "$bad" -ne 0; then
    printf '%s external process failed; inspect individual stage logs\n' "$(date -Is)"
    exit 1
fi
pyrun report_external
printf '%s finished; all external results archived\n' "$(date -Is)"

