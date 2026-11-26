"""Cross-check actual seeds, archive the physical retry and sign final software/audit records."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def plan(name):return {r['scene_id']:r for r in map(json.loads,(H/name).read_text().splitlines())}
orig=plan('plan.jsonl');eff=plan('effective_plan.jsonl');assert set(orig)==set(eff)
recoveries=[]
for sid,initial in orig.items():
    current=eff[sid];meta=read(H/'scenes'/(sid+'.json'))
    assert meta['seed']==current['scene_seed'] and meta['noise_seed']==initial['noise_seed'] and meta['repeat_seed']==initial['repeat_seed']
    if current['scene_seed']!=initial['scene_seed']:
        v=read(H/'rejections'/(sid+'_attempt0.json'));assert current['native_physical_attempt']==1
        assert int(hashlib.sha256(f'pose-admissibility-only|{initial["scene_seed"]}|retry1'.encode()).hexdigest()[:15],16)==current['scene_seed']
        recoveries.append(dict(scene=sid,initial_seed=initial['scene_seed'],accepted_seed=current['scene_seed'],native_rejection=v['exception']))
checks=read(H/'support_gate_coverage.json')['intervals']
assert all(y==24 for d in checks.values() for y in d.values())
files=['COMPLETE.json','DESIGN.json','plan.jsonl','effective_plan.jsonl','development_READY.json','test_READY.json','support_gate_coverage.json','admissible.py','audit.py','domain.py','verify_generation.py','logs/generator.log','logs/audit.log','logs/admissibility.log','logs/domain.log']
files+=['rejections/'+p.name for p in sorted((H/'rejections').glob('*.json'))]
files+=['logs/'+p.name for p in sorted((H/'logs').glob('physical_retry*.log'))]
out={'files':{n:sha(H/n) for n in files},'recoveries':recoveries,'active_by_role_budget':checks,'source_closure_mm':read(H/'COMPLETE.json')['position_closure_mm']}
(H/'VERIFIED.json').write_text(json.dumps(out,indent=2)+'\n')

