#!/usr/bin/env bash
set -euo pipefail
B=snapshots/V7_adopted_20261121
while [[ ! -s "$B/provenance/project_copy_complete" ]]; do
 if ! kill -0 3428216 2>/dev/null; then echo 'copy did not complete'; exit 1; fi
 sleep 8
done
scripts/network_python "$B/provenance/verify.py" --with-origin > "$B/provenance/verify.log" 2>&1
"$B/replay-readonly.sh" scripts/network_python - < "$B/provenance/smoke.py" > "$B/provenance/world_smoke.json"
scripts/network_python - <<'PY'
from pathlib import Path
import datetime,json,hashlib
h=Path('snapshots/V7_adopted_20261121');p=h/'provenance'
s=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
r=json.loads((p/'verification.json').read_bytes());u=json.loads((p/'usd_smoke.json').read_bytes());w=json.loads((p/'world_smoke.json').read_bytes())
assert w==json.loads((p/'origin_world_smoke.json').read_bytes())
assert u['assets_opened']==43 and r['origin_verified'] and r['source_independent_inodes'] and len(w['tests'])==6
d={'release':'original V7 before reconstruction','status':'COMPLETE','created_at':datetime.datetime.now().astimezone().isoformat(),'project_results':r,'usd_models_opened':u['assets_opened'],'isolated_world_inference_tests':len(w['tests']),'receipts_sha256':{f.relative_to(h).as_posix():s(f) for f in ([h/'README.md',h/'replay-readonly.sh']+[p/x for x in ('verification.json','artifacts.sha256.jsonl','assets_sha256.json','asset_graph.json','world_smoke.json','origin_world_smoke.json','usd_smoke.json','genshin_pip_freeze.txt','isaac_version.txt','verify.py','copy.sh','experiment_roots.txt','project_filters.txt','smoke.py','check_usd.py','assets.py','finish.sh')])}}
tmp=h/'COMPLETE.json.tmp';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(h/'COMPLETE.json')
print(d['created_at'],r['all_files'],r['bytes'],s(h/'COMPLETE.json'),flush=True)
PY
