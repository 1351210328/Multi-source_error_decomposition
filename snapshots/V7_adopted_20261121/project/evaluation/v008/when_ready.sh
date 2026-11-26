#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
r=$1
for ((i=0;i<720;i++));do [[ ! -e "../../runs/$r/finished.json" ]] || break; sleep 5;done
test -f "../../runs/$r/finished.json"
bash ../../scripts/network_python paired_development.py --run "$r" --output "runs/$r"
