"""Independent no-tuning confirmation by source, axis, arm, budget and input visibility."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import collections,csv,json,sys
import numpy as np
import torch
from .reference_candidate.challenge import make_bias
from .formal import fold,init
from .physical.envelope_max_forward import forward
from rebuild_v7_20261121.training.bridge import make_scene,subsets,stable,episode
from rebuild_v7_20261121.studies.variants import alternate_field
H=Path(__file__).resolve().parent;G=H/'local_native_confirm';D=H/'confirmation'
MODULE='total_preserve_20261121.physical.envelope_max_forward'
REGIMES=('ordinary','alternate_field','command_only','common_mode')
PROFILES=('position_only','mixed','scene_hidden','full','orientation_hidden','load_hidden','onsite_known','onsite_groups')
BUDGETS=(8,16,32,64,128,256)
def read(p):return json.loads(p.read_bytes())
def one(r):
    sid=r['scene_id'];meta=read(G/'scenes'/f'{sid}.json');model=read(G/'models'/f"{r['model']}.json")
    with np.load(G/'arrays'/f'{sid}.npz',allow_pickle=False) as z:arr={k:z[k] for k in z.files}
    dx=make_bias(arr['target_position_mm'],model['reach_reference_mm'],sid)
    rows=[]
    for variant in REGIMES:
        a=dict(arr);md=meta
        if variant=='alternate_field':a,md=alternate_field(arr,meta,model,sid)
        if variant in ('command_only','common_mode'):
            a['target_position_mm']=a['target_position_mm']+dx
            if variant=='command_only':
                a['source_position_mm']=a['source_position_mm'].copy();a['source_position_mm'][:,:,3]-=dx[:,None]
            else:a['observed_position_mm']=a['observed_position_mm']+dx[a['row_pose']]
        sc=make_scene(a,md,model)
        for b in BUDGETS:
            for fi,(s,q) in enumerate(subsets(sc,b,stable(sid,'local-native-evaluation'))):
                for prof in PROFILES:
                    p,y=episode(sc,s,q,'scene_hidden' if prof.startswith('onsite_') else prof,stable(sid,'local_mask_v1'))
                    if prof.startswith('onsite_'):
                        p['angle_mask'].zero_();p['observed'][:,3:]=0
                        if prof=='onsite_groups':
                            for part in ('support','query'):
                                for key in ('kg','kg_mask','com','com_mask'):p[part][key].zero_()
                    a0,a1,t,v,closure=fold(p);u0=a0[:,3,:3];u1=a1[:,3,:3];tar=y.numpy()[:,3,:3];e0=abs(u0-tar);e1=abs(u1-tar)
                    changed=u0!=u1;diff=e1-e0
                    rows.append(dict(scene=sid,robot=r['model'],regime=variant,b=b,fold=fi,profile=prof,n=len(q),changed=changed.sum(0).tolist(),
                        worse=((diff>0)&changed).sum(0).tolist(),max_degradation=diff.max(0).clip(min=0).tolist(),
                        sources_identical_except_unknown_xyz=True,closure=closure,
                        base_abs=e0.sum(0).tolist(),new_abs=e1.sum(0).tolist(),base_sq=(e0**2).sum(0).tolist(),new_sq=(e1**2).sum(0).tolist(),
                        base_hit=(e0<=.158004).sum(0).tolist(),new_hit=(e1<=.158004).sum(0).tolist()))
    (D/(sid+'.json')).write_text(json.dumps(rows,allow_nan=False));return sid
def summarize(rs):
    groups=collections.defaultdict(list)
    for r in rs:
        for robot in (r['robot'],'all'):
            groups[robot,r['regime'],r['b'],r['profile']].append(r)
    rows=[]
    for (robot,reg,b,prof),rr in groups.items():
        n=sum(x['n'] for x in rr);ar=lambda k:np.asarray([x[k] for x in rr]).sum(0)
        for i in range(3):
            bh,nh,ba,na,bs,ns=(ar(k)[i] for k in ('base_hit','new_hit','base_abs','new_abs','base_sq','new_sq'))
            rows.append(dict(robot=robot,regime=reg,budget=b,profile=prof,axis='XYZ'[i],n=n,changed=int(ar('changed')[i]),worse=int(ar('worse')[i]),base_hit=int(bh),new_hit=int(nh),
                base_mae=ba/n,new_mae=na/n,base_rms=(bs/n)**.5,new_rms=(ns/n)**.5,passed=bool(nh>=bh and na<=ba and ns<=bs)))
    with (D/'unknown_by_stratum.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    res={}
    for reg in REGIMES:
        sr=[r for r in rs if r['regime']==reg];cells=[r for r in rows if r['regime']==reg and r['robot']!='all']
        res[reg]=dict(folds=len(sr),n=sum(x['n'] for x in sr),changed_axes=int(np.sum([r['changed'] for r in sr])),individual_abs_worse=int(np.sum([r['worse'] for r in sr])),failed_per_model_source_axis_groups=sum(not r['passed'] for r in cells),groups=len(cells),max_closure=max(x['closure'] for x in sr))
    (D/'summary.json').write_text(json.dumps(res,indent=2));print(res)
if __name__=='__main__':
    D.mkdir(exist_ok=True);path=G/'effective_plan.jsonl'
    if not path.is_file():path=G/'plan.jsonl'
    recs=[json.loads(l) for l in path.read_text().splitlines()];assert len(recs)==12
    if sys.argv[1]=='run':
        todo=[r for r in recs if not (D/(r['scene_id']+'.json')).is_file() and (G/'receipts'/(r['scene_id']+'.json')).is_file()]
        if todo:
            with ProcessPoolExecutor(12,initializer=init,initargs=(MODULE,)) as pool:print(list(pool.map(one,todo)))
    if all((D/(r['scene_id']+'.json')).is_file() for r in recs):summarize([x for r in recs for x in read(D/(r['scene_id']+'.json'))])

