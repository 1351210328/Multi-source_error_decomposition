#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
name=strict_growth_1200_v012_s41
dest="evaluation/v003/runs/${name}_adaptation"
scripts/network_python - <<'PY'
from pathlib import Path
import json
from audit.training_partitions import verify_completed
run=Path('runs/strict_growth_1200_v012_s41').resolve()
result=verify_completed(run)
Path('evaluation/v010/training_lineage.json').write_text(json.dumps(result,indent=1)+'\n')
PY
if [[ ! -f "$dest/finished.json" ]]; then
  scripts/network_python evaluation/v006/adaptation_comparison.py --model-dir "runs/$name/code" --checkpoint "runs/$name/best.pt" --steps 12 --output "$dest"
fi
if [[ ! -f "evaluation/reports/e3_v012/paired_comparisons_64.json" ]]; then
  scripts/network_python evaluation/v006/build_e3_report.py --runs "$name" --output evaluation/reports/e3_v012
fi
scripts/network_python evaluation/v010/source_shift.py
