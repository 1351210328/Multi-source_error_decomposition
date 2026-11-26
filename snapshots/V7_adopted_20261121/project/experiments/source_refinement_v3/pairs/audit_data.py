"""Audit physical provenance without running a predictor or reporting any held-out response amplitudes."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import os, time, json, hashlib, fcntl, sys
import numpy as np
from dataset import HERE,ROOT,PROD,NATIVE,read,digest,tables,list_pairs
from fast_scene import ensure_cache
FRESH=HERE/'fresh';OUT=HERE/'audit'
def atomic(path,value):
    path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');os.replace(tmp,path)
def state(k,stage):
    s=stage/'receipts'/(k+'.json')
    if s.exists():return 'accepted'
    if (stage/'errors'/(k+'.json')).exists():return 'rejected'
    return 'pending'
def check(k):
    parents,vs=tables();p=vs[k];parent=p['paired_parent_id'];rr=Path(parents[parent]['root'])
    src=read(rr/'receipts'/(parent+'.json'));got=read(NATIVE/'receipts'/(k+'.json'))
    plan=got['plan'];n=got['dataset']['rows'];gr=got['verification'];truth=got['dataset']['sha256']
    checks={x:y for x,y in p.items() if plan[x]!=y}
    if checks:raise ValueError('Unregistered physical settings')
    assert n==src['dataset']['rows'] and gr['native_replay']==1000 and gr['independent_counterfactual_conditions']==10
    assert plan['paired_parent_sha256']==src['dataset']['sha256'] and plan['paired_parent_scene_sha256']==src['scene_sha256']
    assert digest(NATIVE/('data/'+k+'.csv'))==truth and digest(NATIVE/('scenes/'+k+'.json'))==got['scene_sha256']
    assert digest(NATIVE/('accepted/'+k+'.json'))==got['acceptance_sha256'] and digest(HERE/'code/variant/SHA256SUMS')==got['code_manifest_sha256']
    fresh=rr==FRESH
    if fresh:assert src['code_manifest_sha256']==digest(HERE/'code/fresh/SHA256SUMS')
    cc=read(rr/'scenes'/(parent+'.json'));dc=read(NATIVE/'scenes'/(k+'.json'))
    for field in ('noise_seed','repeat_seed','seed','repeat_counts_per_pose','payload_mass_levels_kg','nominal_base_position_scene_mm','nominal_base_quaternion_wxyz'):
        assert cc[field]==dc[field],field
    for field in cc['unknown_field']:
        a,b=cc['unknown_field'][field],dc['unknown_field'][field]
        if field=='mean_amplitude_mm':
            assert np.allclose(np.array(a)*plan['field_gain'],b,atol=1e-12,rtol=1e-12)
        else:assert a==b,field
    for nm,dl in [('joint_offset_deg','delta_joint_deg'),('installation_translation_scene_mm','delta_translation_mm'),('installation_euler_scene_deg','delta_euler_deg')]:
        assert np.allclose(np.array(cc[nm])+plan[dl],dc[nm],atol=1e-12)
    h0,h1=ensure_cache(parent,rr),ensure_cache(k,NATIVE)
    with np.load(h0.with_suffix('.npz'),allow_pickle=False) as a,np.load(h1.with_suffix('.npz'),allow_pickle=False) as b:
        for col in ('pose','mass','repeat','group_by_pose','load_values','fields'):assert np.array_equal(a[col],b[col]),col
        fields=a['fields'].tolist();av=a['values'];bv=b['values']
        col=lambda s: np.array([fields.index(z) for z in s])
        q=col([f'joint_angle_ideal_{i}_deg' for i in range(1,7)])
        assert np.allclose(av[:,q],bv[:,q],rtol=0,atol=1e-9)
        unk=col([f'position_error_unknown_{i}_mm' for i in 'xyz']);mu=col([f'unknown_mean_{i}_mm' for i in 'xyz'])
        assert np.allclose(av[:,unk]-av[:,mu],bv[:,unk]-bv[:,mu],rtol=0,atol=1e-8), 'Independent repeat noise was inadvertently redrawn'
    rec={'parent':parent,'variant':k,'role':p['role'],'mechanism':p['mechanism'],'model':p['model_key'],'rows':n,'replayed_pose_mass_states':1000,
         'independent_source_replay_conditions':10,'match_command_repeat_noise':True,'baseline_raw_sha256':src['dataset']['sha256'],'variant_raw_sha256':truth,
         'native_receipt_sha256':digest(NATIVE/'receipts'/(k+'.json')),'baseline_receipt_sha256':digest(rr/'receipts'/(parent+'.json')),
         'independent_fresh_parent':fresh}
    atomic(OUT/('by_variant/'+k+'.json'),rec)
def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'verify.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        parents,vs=tables()
        while True:
            pending=[];eligible=[]
            for k,v in vs.items():
                if (OUT/'by_variant'/(k+'.json')).exists():continue
                if state(k,NATIVE)=='accepted':eligible.append(k)
                elif state(k,NATIVE)=='pending' and state(v['paired_parent_id'],Path(parents[v['paired_parent_id']]['root']))!='rejected':pending.append(k)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(check,eligible))
            reports=[read(p) for p in (OUT/'by_variant').glob('*.json')];by_role={}
            for role in ('train','development','blind'):
                r=[x for x in reports if x['role']==role];des=[k for k,v in vs.items() if v['role']==role]
                rejected={k:read(NATIVE/'errors'/(k+'.json'))['error'] for k in des if state(k,NATIVE)=='rejected'}
                by_role[role]=dict(planned=len(des),accepted=len(r),verified_unique_parents=len({x['parent'] for x in r}),
                    verified_models=len({x['model'] for x in r}),native_variant_rows=sum(x['rows'] for x in r),by_mechanism=dict(Counter(x['mechanism'] for x in r)),
                    rejected_interventions=rejected,unavailable_parent_count=len({vs[k]['paired_parent_id'] for k in des if state(vs[k]['paired_parent_id'],Path(parents[vs[k]['paired_parent_id']]['root']))=='rejected'}))
                finished_ids={x['variant'] for x in r}
                bad_parent=[k for k in des if state(vs[k]['paired_parent_id'],Path(parents[vs[k]['paired_parent_id']]['root']))=='rejected']
                if len(finished_ids)+len(rejected)+len(bad_parent)==len(des):
                    closed=dict(by_role[role],role=role,closed=True,design_sha256=digest(HERE/'design.json'),
                               accepted_ids=sorted(finished_ids),rejected_parent_variant_ids=sorted(bad_parent),
                               individual_audit_sha256={k:digest(OUT/('by_variant/'+k+'.json')) for k in sorted(finished_ids)})
                    path=OUT/('closed_'+role+'.json')
                    if path.exists():assert read(path)==closed
                    else:atomic(path,closed)
            status=dict(design_sha256=digest(HERE/'design.json'),roles=by_role,completed=not pending,
                native_src_sha256=digest(HERE/'code/variant/SHA256SUMS'),baseline_src_sha256=digest(HERE/'code/fresh/SHA256SUMS'),no_predictor=True)
            atomic(OUT/'status.json',status)
            if not pending:
                atomic(OUT/'finished.json',status);break
            time.sleep(12)
if __name__=='__main__':main()

