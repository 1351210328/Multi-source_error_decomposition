"""Paired source perturbation and geometry-by-field tests on a fixed, held-out panel."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json,os,sys
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;PROJECT=H.parent;GEN=PROJECT/'generation'
sys.path.insert(0,str(PROJECT))
from training.bridge import make_scene,subsets,episode,BUDGETS
from variants import source_off,alternate_field
PROFILES=('position_only','scene_hidden','mixed','full')
T=.158004
def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def seed(*v):return int(sha256(repr(v).encode()).hexdigest()[:12],16)
def panel():
    bins=defaultdict(list)
    for line in (GEN/'plan.jsonl').read_text().splitlines():
        v=json.loads(line)
        if v['role'] in ('test','heldout_model'):bins[v['model']].append(v)
    assert len(bins)==43
    chosen=[s for model in sorted(bins) for s in sorted(bins[model],key=lambda x:x['scene_id'])[:2]]
    assert len(chosen)==86
    return chosen
def document(p,doc):
    text=json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if p.exists() and p.read_text()!=text:raise ValueError(f'Frozen document changed: {p}')
    p.write_text(text)
def setup():
    global model
    from training.model import load_model
    lock=json.loads((PROJECT/'training/release.json').read_bytes());path=PROJECT/lock['checkpoint']
    if sha(path)!=lock['checkpoint_sha256']:raise RuntimeError('Checkpoint integrity mismatch')
    model=load_model(path).eval();torch.set_num_threads(1)
def predict(scene,support,query,profile,random_seed):
    from training.model import predict as forward
    public,lab=episode(scene,support,query,profile,seed=random_seed)
    with torch.inference_mode():
        result=forward(model,public,refine=True)
    parts=result['parts'].detach().cpu().double().numpy();total=result['total'].detach().cpu().double().numpy()
    y=lab.detach().cpu().double().numpy()
    if y.shape!=parts.shape or not np.isfinite(parts).all() or np.max(np.abs(parts.sum(1)-total))>1e-4:raise ValueError('Source/total interface')
    return parts,total,y
def run_one(spec):
    dst=H/'cells'/(spec['scene_id']+'.npz')
    if dst.exists():return
    sid=spec['scene_id'];robot=json.loads((GEN/'models'/(spec['model']+'.json')).read_bytes())
    meta=json.loads((GEN/'scenes'/(sid+'.json')).read_bytes())
    with np.load(GEN/'arrays'/(sid+'.npz'),allow_pickle=False) as z:arr={k:z[k] for k in z.files}
    ordinary=make_scene(arr,meta,robot)
    variants=[make_scene(*source_off(arr,meta,i),robot) for i in range(4)]
    alternative=make_scene(*alternate_field(arr,meta,robot,sid),robot)
    shape=(len(BUDGETS),len(PROFILES));n=np.zeros(shape,np.int64)
    hits=np.zeros((*shape,2,4,3),np.int64);sse=np.zeros((*shape,2,4,2));total_sse=np.zeros((*shape,2,2))
    # Mechanism changed, output source, domain (position vs angular), scalar moment.
    effect=np.zeros((*shape,4,4,2,4))
    for bi,b in enumerate(BUDGETS):
        folds=subsets(ordinary,b,seed(sid,'folds'))
        cover=np.concatenate([q for s,q in folds]);assert np.array_equal(np.sort(cover),np.arange(len(ordinary['pose'])))
        for pi,p in enumerate(PROFILES):
            for fi,(s,q) in enumerate(folds):
                key=seed(sid,p,fi,'visibility')
                base,bt,y=predict(ordinary,s,q,p,key)
                alt,at,yt=predict(alternative,s,q,p,key);n[bi,pi]+=len(q)
                for j,(out,t,truth) in enumerate(((base,bt,y),(alt,at,yt))):
                    e=out-truth;hits[bi,pi,j]+=(np.abs(e[:,:,:3])<=T).sum(0)
                    sse[bi,pi,j]+=(e.reshape(len(q),4,2,3)**2).sum((0,3))
                    total_sse[bi,pi,j]+=((t-truth.sum(1)).reshape(len(q),2,3)**2).sum((0,2))
                for i,other in enumerate(variants):
                    v,_,yy=predict(other,s,q,p,key)
                    dp=(base-v).reshape(len(q),4,2,3);dt=(y-yy).reshape(len(q),4,2,3)
                    effect[bi,pi,i]+=np.stack([(dp*dp).sum((0,3)),(dt*dt).sum((0,3)),((dp-dt)**2).sum((0,3)),(dp*dt).sum((0,3))],axis=-1)
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,scene=sid,model=spec['model'],role=spec['role'],n=n,hits=hits,sse=sse,total_sse=total_sse,effect=effect);tmp.replace(dst)
def main():
    par=argparse.ArgumentParser();par.add_argument('--workers',type=int,default=20);par.add_argument('--freeze-only',action='store_true');a=par.parse_args()
    specs=panel()
    document(H/'panel_design.json',{'scene_ids':[v['scene_id'] for v in specs],'plan_sha256':sha(GEN/'plan.jsonl'),'variants_sha256':sha(H/'variants.py'),'profiles':PROFILES,'budgets':BUDGETS,'seed_rule':'fixed per installation and fold; public mask independent of generator variant; all poses and repetitions exhaustively covered at every budget','primary_profile':'position_only','source_order':['installation translation','effective joint offsets','load','unknown field'],'effect_stats':['pred SSE','truth SSE','difference SSE','inner product'],'field_law_normalization':'same per-axis per-scene RMS across baseline and alternative. Distinct robots are also summarized with equal model weights.'})
    if a.freeze_only:return
    if not (PROJECT/'training/release.json').exists():raise RuntimeError('Frozen fit required')
    (H/'cells').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=setup) as pool:
        for i,_ in enumerate(pool.map(run_one,specs),1):print(i,len(specs),flush=True)
if __name__=='__main__':main()

