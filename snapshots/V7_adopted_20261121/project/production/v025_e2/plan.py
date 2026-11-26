"""Freeze paired development and held-out test parent assignments before E2 outcomes."""
import collections,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];strict=root/'strict_v1';out=root/'e2_v1/plans'
def h(x):return hashlib.sha256(x.encode()).hexdigest()
all_items=[json.loads(f.read_text()) for f in (strict/'receipts').glob('*.json')]
eligible={split:[r for r in all_items if r['plan']['evaluation_splits']['seen_model_scene_holdout']==split] for split in ('development','test')}
held={};rows=[]
for split,n in [('development',4),('test',8)]:
    by_brand=collections.defaultdict(list)
    for r in eligible[split]:by_brand[r['plan']['brand']].append(r)
    brands=sorted(by_brand,key=lambda b:h('e2_interventions_v1|'+split+'|'+b))
    if len(brands)<n:raise ValueError('Insufficient brand coverage for preregistered selection')
    parents=[]
    for brand in brands[:n]:
        r=min(by_brand[brand],key=lambda s:h('e2_interventions_v1|'+split+'|'+s['dataset']['scene_id']))
        parent=r['dataset']['scene_id'];seed=int(h('com_position_v1|'+parent)[:8],16)
        alt_com=[[25,15,75],[-25,15,75],[25,-15,90],[-25,-15,90]][seed%4]
        parents.append(dict(key=parent,brand=brand,model=r['plan']['model_key'],parent_fixed_scene_id=r['plan']['parent_fixed_scene_id'],
                    strict_receipt_sha256=hashlib.sha256((strict/'receipts'/(parent+'.json')).read_bytes()).hexdigest(),baseline_csv_sha256=r['dataset']['sha256']))
        for kind,com,alpha in [('com_shift',alt_com,0.),('nonlinear_compliance',[0,0,50],.35),('joint_intervention',alt_com,.35)]:
            rec=r['plan'].copy();identifier='phys_'+h('e2_intervention_v1|'+parent+'|'+kind+'|'+str(com)+'|'+str(alpha))
            rec.update(physical_instance_id=identifier,scene_id='e2_'+kind+'_'+parent,paired_parent_id=parent,paired_parent_sha256=r['dataset']['sha256'],
              paired_parent_scene_sha256=hashlib.sha256((strict/'scenes'/(parent+'.json')).read_bytes()).hexdigest(),mechanism=kind,
              e2_com_flange_mm=com,e2_alpha=alpha,physical_spec_sha256=h(rec['physical_spec_sha256']+'|'+kind+'|'+str(com)+'|'+str(alpha)),
              e2_design='quasi-static shared parent pose records/parameters/noise; applied torque- and mass-dependent response; independent reporting only')
            rows.append(rec)
    held[split]=parents
assert not ({r['parent_fixed_scene_id'] for r in held['development']}&{r['parent_fixed_scene_id'] for r in held['test']})
(out/'parents.json').write_text(json.dumps(dict(sampling='one parent per selected brand; stable ordering based on split and parent hashes before outcomes',parents=held,split_role=dict(development='development checks only',test='locked final evaluation only')),indent=2))
(out/'scenes.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
print({k:len(v) for k,v in held.items()},len(rows))
