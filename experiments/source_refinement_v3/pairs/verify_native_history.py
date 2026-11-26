"""Numerically replay the three already-public historical E2 development interventions."""
import json,os,subprocess
from pathlib import Path
import numpy as np
from freeze_design import HERE,ROOT,PROD,STRICT,read,txt,save,digest
from audit_data import atomic
def main():
    old=PROD/'e2_v1';target=HERE/'equivalence';target.mkdir(exist_ok=True)
    e=json.loads((old/'development_paired.jsonl').read_text().splitlines()[0])
    ref=e['interventions']
    assert e['paired_parent_id'] not in {v['parent'] for v in read(HERE/'design.json')['roles']}
    plans=[]
    for x in ref:
        r=read(old/'receipts'/(x['id']+'.json'));plan=dict(r['plan'],parent_data_root=str(STRICT),
             delta_joint_deg=[0.]*6,delta_translation_mm=[0.]*3,delta_euler_deg=[0.]*3,field_gain=1.)
        assert plan['evaluation_splits']['seen_model_scene_holdout']=='development'
        plans.append(plan)
    txt(target/'plans/replay.jsonl',''.join(json.dumps(x)+'\n' for x in plans))
    for k in ('scenes','data','accepted','base_views_v2','models','receipts','claims','errors'):(target/k).mkdir(exist_ok=True)
    tmp=HERE/'runtime/equivalence';tmp.mkdir(exist_ok=True)
    for k in ('portable','cache','home','tmp'):(tmp/k).mkdir(exist_ok=True)
    env=dict(os.environ,HOME=str(tmp/'home'),TMPDIR=str(tmp/'tmp'),XDG_CACHE_HOME=str(tmp/'cache'),XDG_DATA_HOME=str(tmp/'home/.local/share'),XDG_CONFIG_HOME=str(tmp/'home/.config'),
             PAIR_GPU='0',OMNI_KIT_ACCEPT_EULA='YES',ACCEPT_EULA='Y',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    if any(not (target/'receipts'/(x['id']+'.json')).exists() for x in ref):
        with (target/'isaac.log').open('a') as f:
            subprocess.run(list(map(str,[ROOT.parent/'isaac-sim/python.sh',HERE/'code/variant/generate_plan.py','--portable-root',tmp/'portable','--shard','0','--shards','1','--output',target/'staging','--plan',target/'plans/replay.jsonl'])),env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    import csv
    results=[]
    for x in ref:
        k=x['id'];r=read(target/'receipts'/(k+'.json'));oldr=read(old/'receipts'/(k+'.json'))
        def load(dir):
            with (dir/'data'/(k+'.csv')).open() as handle:
                reader=csv.DictReader(handle);fields=[f for f in reader.fieldnames if f not in ('pose_id','robot_model','scene_id','sample_id')];keys=[];data=[]
                for row in reader:
                    keys.append([row[n] for n in ('sample_id','pose_id','robot_model','scene_id')])
                    data.append([float(row[f]) for f in fields])
                return fields,keys,np.array(data)
        a,ka,va=load(target);b,kb,vb=load(old)
        assert a==b and ka==kb
        diff=np.abs(va-vb)
        # Native solver may differ in the final floating-point bits.
        mm=max(float(np.max(diff[:,i])) for i,f in enumerate(a) if ('position_error' in f or 'unknown_mean_' in f) and f.endswith('_mm'))
        deg=max(float(np.max(diff[:,i])) for i,f in enumerate(a) if 'orientation_error' in f and f.endswith('_deg'))
        with np.load(target/'base_views_v2'/(k+'.npz'),allow_pickle=False) as av,np.load(old/'base_views_v2'/(k+'.npz'),allow_pickle=False) as bv:
            base_max={f:float(np.max(np.abs(av[f]-bv[f]))) for f in ('source_position_mean_mm','source_orientation_rotvec_deg','total_position_mean_mm','total_orientation_rotvec_deg','observed_total_position_mm')}
        assert mm<.01 and deg<.001 and all(v<(.001 if key.endswith('deg') else .01) for key,v in base_max.items())
        results.append(dict(mechanism=x['mechanism'],id=k,n_rows=len(ka),n_numeric_fields=len(a),csv_bitwise=(r['dataset']['sha256']==oldr['dataset']['sha256']),
            max_scene_position_difference_mm=mm,max_scene_source_orientation_difference_deg=deg,base_frame_differences=base_max))
    atomic(target/'finished.json',dict(parent=e['paired_parent_id'],split='historical E2 development only; excluded from all new population counts',replays=results))
if __name__=='__main__':main()

