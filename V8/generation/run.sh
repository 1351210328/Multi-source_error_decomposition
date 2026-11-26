#!/usr/bin/env bash
# Resume the declared scene population and role verifications without restarting live siblings.
set -euo pipefail
h=$(cd "$(dirname "$0")" && pwd)
cd "$h/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$h/logs" "$h/control" "$h/receipts"
scripts/network_python "$h/create_plan.py"
test -s "$h/../protocol/generation_plan.sha256"
sha256sum -c "$h/../protocol/generation_plan.sha256"
live(){
 local pidfile=$h/logs/$1.pid
 if [[ -r $pidfile && -r /proc/$(cat "$pidfile")/cmdline ]];then
   tr '\0' ' ' < "/proc/$(cat "$pidfile")/cmdline" | grep -Fq "$2"
 else return 1;fi
}
service(){
 local name=$1 needle=$2
 shift 2
 if live "$name" "$needle"; then return 0; fi
 nohup setsid "$@" >> "$h/logs/$name.log" 2>&1 < /dev/null &
 echo $! > "$h/logs/$name.pid"
}
if [[ ! -f "$h/COMPLETE.json" ]];then
 if [[ ! -f "$h/native_validation_summary.json" ]];then
   service dispatch adaptive_dispatch.py flock -n "$h/dispatcher.lock" scripts/network_python "$h/adaptive_dispatch.py"
   service partition_audit audit_roles.py nice -n 4 scripts/network_python "$h/audit_roles.py"
   service physical_retry physical_retry.py nice -n 8 scripts/network_python "$h/physical_retry.py"
 fi
 service completion finish.py nice -n 8 scripts/network_python "$h/finish.py"
fi

