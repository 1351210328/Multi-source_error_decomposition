"""Replay registered fixed-frame calibration shifts and add an independent internal-lever stress test."""
import argparse,csv,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ..reference_candidate.challenge import make_bias
from rebuild_v7_20261121.training.bridge import make_scene,subsets,stable,episode,BUDGETS
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from . import candidate
D=Path(__file__).resolve().parent
PROF=('position_only','mixed','scene_hidden','full','orientation_hidden','load_hidden','onsite_known','onsite_groups')
def read(f):return json.loads(f.read_bytes())
def init():
    global net
    torch.set_num_threads(1);net=released()
def internal_bias(a,m,model,sid):
    # A position-channel mismatch with a known rotating lever, anchored to one internal link.
    # All three original physical source labels are kept; this is a controlled metrology/reference test.
    sc=make_scene(a,m,model);geo=sc['geom'];p=np.array(a['target_position_mm']);rng=np.random.default_rng(stable(sid,'addback-internal-link-2026-11-21'))
    j=int(rng.integers(1,5));f=geo['link_frames'][:,j].numpy();o=geo['origins'][:,j].numpy()
    axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
    d=Rotation.from_rotvec(np.deg2rad(.15)*(f@axis)).apply(p-o)-(p-o)
    return d
def evaluate(arg):
    root,r,kind=arg;sid=r['scene_id'];m=read(root/'scenes'/f'{sid}.json');model=read(root/'models'/(r['model']+'.json'))
    with np.load(root/'arrays'/f'{sid}.npz') as z:a={k:z[k] for k in z.files}
    shift=(make_bias(a['target_position_mm'],model['reach_reference_mm'],sid) if kind=='coordinate' else internal_bias(a,m,model,sid))
    original=root.name=='local_native' and kind=='coordinate'
    records=[]
    for reg in ('command_only','common_mode'):
        v=dict(a);v['target_position_mm']=a['target_position_mm']+shift
        if reg=='command_only':
            v['source_position_mm']=a['source_position_mm'].copy()
            v['source_position_mm'][:,:,3]-=shift[:,None]
        else:v['observed_position_mm']=a['observed_position_mm']+shift[a['row_pose']]
        sc=make_scene(v,m,model)
        for b in BUDGETS:
            for fi,(s,q) in enumerate(subsets(sc,b,stable(sid,'local-native-evaluation'))):
                for prof in (PROF[:6] if original else PROF):
                    seed=stable(sid,'refbias',b,fi,prof) if original else stable(sid,'local_mask_v1')
                    p,y=episode(sc,s,q,'scene_hidden' if prof.startswith('onsite_') else prof,seed)
                    if prof.startswith('onsite_'):
                        p['angle_mask'].zero_();p['observed'][:,3:]=0
                        if prof=='onsite_groups':
                            for block in ('support','query'):
                                for k in ('kg','kg_mask','com','com_mask'):p[block][k].zero_()
                    poses=candidate.gate(p);on=poses and candidate.use_direct(net,p)
                    delta=np.zeros((3,3));cnt=0;tl=np.zeros(2);worse=np.zeros(3,dtype=int);clos=0.
                    if on:
                        with torch.inference_mode():
                            base=predict(net,p);out=candidate.forward(net,p)
                        a0=base['parts'].numpy();a1=out['parts'].numpy();t=out['total'].numpy()
                        assert np.array_equal(a0[:,:3],a1[:,:3]) and np.array_equal(a0[:,:,3:],a1[:,:,3:]);clos=float(np.max(np.abs(t-a1.sum(1))));assert clos<1e-9
                        truth=y.numpy()[:,3,:3];x=np.abs(a0[:,3,:3]-truth);z=np.abs(a1[:,3,:3]-truth)
                        delta=np.stack([((z<=.158004).sum(0)-(x<=.158004).sum(0)),(z-x).sum(0),((z-x)*(z+x)).sum(0)])
                        cnt=int(np.any(a0[:,3,:3]!=a1[:,3,:3],1).sum());worse=(z>x).sum(0)
                        tl=np.array([np.abs(tx-sc['observation'][q,:3]).sum() for tx in (base['total'][:,:3].numpy(),t[:,:3])])
                    records.append(dict(scene=sid,arm=r['model'],role=r['role'],kind=kind,panel=root.name,reg=reg,b=b,profile=prof,fold=fi,n=len(q),geometry_evidence=bool(poses),selected=bool(on),
                        changed_queries=cnt,delta=delta.tolist(),individual_abs_worse=worse.tolist(),total_active_abs=tl.tolist(),closure=clos))
    return records
def main():
    arg=argparse.ArgumentParser();arg.add_argument('which',choices=['prior','new']);o=arg.parse_args()
    inp=[]
    for name,kind in ([('local_native','coordinate'),('local_native_confirm','coordinate')] if o.which=='prior' else [('local_native_confirm','internal')]):
        root=D.parent/name;rs=[json.loads(l) for l in (root/'effective_plan.jsonl').read_text().splitlines()];inp.extend([(root,r,kind) for r in rs])
    with ProcessPoolExecutor(14,initializer=init) as pool:rr=[r for records in pool.map(evaluate,inp) for r in records]
    dst=D/'verify';dst.mkdir(exist_ok=True)
    (dst/(o.which+'_shift_cells.json')).write_text(json.dumps(rr,allow_nan=False))
    import collections
    sums=[]
    for panel,role,kind,reg in sorted({(r['panel'],r['role'],r['kind'],r['reg']) for r in rr}):
        rows=[r for r in rr if (r['panel'],r['role'],r['kind'],r['reg'])==(panel,role,kind,reg)]
        by=collections.defaultdict(list)
        for r in rows:by[r['arm'],r['b'],r['profile']].append(np.asarray(r['delta']))
        fails=0
        for ds in by.values():
            hits,mae,sq=np.sum(ds,0);fails+=int(np.sum((hits<0)|(mae>0)|(sq>0)))
        sums.append(dict(panel=panel,role=role,kind=kind,reg=reg,folds=len(rows),queries=sum(r['n'] for r in rows),nominal_gate=sum(r['geometry_evidence'] for r in rows),direct_chosen=sum(r['selected'] for r in rows),
           exact_output_changes=sum(r['changed_queries'] for r in rows),source_worse_coords=int(np.sum([r['individual_abs_worse'] for r in rows])),regressed_unknown_axis_strata=fails,unknown_axis_strata=len(by)*3,max_closure=max(r['closure'] for r in rows)))
    (dst/(o.which+'_shift_summary.json')).write_text(json.dumps(sums,indent=2));print(sums)
if __name__=='__main__':main()

