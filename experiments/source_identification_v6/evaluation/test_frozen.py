"""Once-only selected-checkpoint comparison at fixed development tolerances."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
V4=ROOT/'experiments/fixed_tolerance_v5/model/constrained'
DATA=ROOT/'experiments/world_sources_v4/model'
sys.path[:0]=[str(ROOT),str(DATA)]
import collect as original
from inference.predict import load_model_class

METHODS=('v5','off','candidate')
SOURCE=('installation','joint','payload','unknown')
SIZES=(8,16,32,64,128,256)
SEED=701199

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def initialize(reg):
    global old,new,limit
    torch.set_num_threads(1)
    def model(ck,code):
        store=torch.load(ck,map_location='cpu',weights_only=True)
        net=load_model_class(Path(code))(**store['model_kwargs'])
        net.load_state_dict(store['state_dict'])
        return net.eval()
    old=model(V4/'best.pt',V4/'code')
    new=model(reg['checkpoint'],reg['code_dir'])
    limit=np.array([reg['position_mm']]*3+[reg['orientation_deg']]*3)

def one(spec):
    _,sid,_,profile,layout=spec
    dest=HERE/'scenes'/(sid+'.npz')
    if dest.exists():return
    sc=original.open_world(sid,expected_split='test')
    count=np.zeros((6,3,4,6),np.int64);single_full=np.zeros((6,3,4,2),np.int64)
    joint=np.zeros((6,3,6),np.int64);whole=np.zeros((6,3,2),np.int64)
    upper=np.zeros((6,6),np.int64);upper_whole=np.zeros((6,2),np.int64)
    sse=np.zeros_like(count,dtype=float);N=np.zeros(6,np.int64);worst=np.zeros(3)
    with torch.inference_mode():
        for bi,b in enumerate(SIZES):
            seen=np.zeros(sc.n_rows,np.uint8)
            for ep in original.episodes(sc,b,SEED,profile=profile,layout=layout):
                context=ep.context()['inputs']
                co=old.condition(context);cn=new.condition(context)
                for st in range(0,len(ep.query_rows),512):
                    ix=ep.query_rows[st:st+512];pub=ep.task(ix)['inputs'];y=ep.numeric(ix)[1]
                    a=old(pub,support_cache=co);parent=old.base_prediction(pub,support_cache=co['parent'])
                    c=new(pub,support_cache=cn)
                    if not torch.equal(a['total'],c['total']) or not torch.equal(a['total'],parent['total']):
                        raise ArithmeticError('frozen total changed')
                    total=a['total'].double().numpy()
                    truth=np.concatenate((y['source_position_mean_mm'],y['source_orientation_rotvec_deg']),axis=-1)
                    ty=np.concatenate((y['total_position_mean_mm'],y['total_orientation_rotvec_deg']),axis=-1)
                    feasible=np.abs(total-ty)<=4*limit
                    upper[bi]+=feasible.sum(0);upper_whole[bi]+=feasible.reshape(-1,2,3).all(2).sum(0)
                    for m,out in enumerate((a,parent,c)):
                        parts=out['parts'].double().numpy()
                        err=parts-truth
                        if not np.isfinite(err).all():raise ArithmeticError('nonfinite component')
                        worst[m]=max(worst[m],np.abs(parts.sum(1)-total).max())
                        ok=np.abs(err)<=limit
                        count[bi,m]+=ok.sum(0);single_full[bi,m]+=ok.reshape(-1,4,2,3).all(3).sum(0)
                        together=ok.all(1);joint[bi,m]+=together.sum(0);whole[bi,m]+=together.reshape(-1,2,3).all(2).sum(0)
                        sse[bi,m]+=np.square(err).sum(0)
                    seen[ix]+=1
            if not np.all(seen==1):raise ValueError('wrong query coverage')
            N[bi]=len(seen)
    if np.max(worst)>5e-5:raise ValueError('nonadditive sources')
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,count=count,single_full=single_full,joint=joint,whole=whole,sse=sse,N=N,upper=upper,upper_whole=upper_whole,worst=worst,model=sc.model,profile=profile,layout=layout)
    tmp.replace(dest)

def report(spec):
    allstats=[]
    for _,s,*_ in spec:
        with np.load(HERE/'scenes'/(s+'.npz')) as f:allstats.append({k:f[k] for k in f.files})
    def stack(k):return np.stack([x[k] for x in allstats])
    n=stack('N');models=stack('model');profile=stack('profile')
    def rates(ix):
        nn=n[ix].sum(0)
        def get(k):
            z=stack(k)[ix].sum(0)
            return z/nn.reshape((-1,)+(1,)*(z.ndim-1))
        return dict(rows_by_budget=nn.tolist(),single_axis=get('count').tolist(),source_three_axes=get('single_full').tolist(),
                    four_sources_same_axis=get('joint').tolist(),four_sources_three_axes=get('whole').tolist(),
                    axis_rmse=np.sqrt(get('sse')).tolist(),upper_same_axis=get('upper').tolist(),upper_three_axes=get('upper_whole').tolist())
    p=stack('whole')/n[:,:,None,None]
    delta=(p[:,:,2,:]-p[:,:,0,:]).mean(1)
    grouped=np.stack([delta[models==m].mean(0) for m in sorted(set(models))])
    rng=np.random.default_rng(561981)
    boot=grouped[rng.integers(len(grouped),size=(3000,len(grouped)))].mean(1)
    result=dict(methods=METHODS,sources=SOURCE,budgets=SIZES,model_count=len(set(models)),installations=len(n),
                max_source_sum_roundoff=stack('worst').max(0).tolist(),identical_frozen_totals=True,
                all=rates(np.ones(len(n),bool)),by_profile={k:rates(profile==k) for k in sorted(set(profile))},
                model_equal_candidate_minus_v5_joint_success=grouped.mean(0).tolist(),
                paired_model_bootstrap_95ci=np.quantile(boot,[.025,.975],axis=0).tolist())
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=28)
    a=ap.parse_args()
    reg=json.loads((HERE/'lock.json').read_bytes())
    for f,h in reg['checksums'].items():
        if sha(Path(f))!=h:raise ValueError('changed locked input '+f)
    specs=original.schedule('test')
    assert len(specs)==427
    (HERE/'scenes').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,initargs=(reg,),mp_context=mp.get_context('fork')) as pool:
        for i,_ in enumerate(pool.map(one,specs),1):
            if i%50==0:print(i,flush=True)
    report(specs)

