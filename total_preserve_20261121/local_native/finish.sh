#!/usr/bin/env bash
set -euo pipefail
h=$(cd "$(dirname "$0")" && pwd)
cd "$h/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for role in development test all; do
 target=12
 [[ $role != all ]] || target=24
 while true; do
   files=( "$h"/receipts/*.json )
   if [[ -f ${files[0]} ]]; then
     if [[ $role == all ]]; then n=${#files[@]}; else n=$(jq -r --arg k "$role" 'select(.role==$k) | .role' "${files[@]}" | wc -l); fi
     [[ $n -ne $target ]] || break
   fi
   sleep 4
 done
 scripts/network_python "$h/audit.py" "$role"
done

