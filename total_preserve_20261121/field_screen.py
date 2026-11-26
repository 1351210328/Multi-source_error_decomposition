"""Constrained development-only learning, with separate support-count and observable-load strata.
Each selected direction is convex-shrunk toward either the original predictor or the zero-mean field prior.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .select_policy import summary
from .root_tasks import mae
H=Path(__file__).resolve().parent
def budget_band(n):
    return 0 if n<=16 else 1 if n<=32 else 2 if n<=64 else 3
def load_class(p):
    s=p['support']
    if bool(s['kg_mask'].any() or s['com_mask'].any()):return 'onsite_known'
    if bool((s['group']>=0).any()):return 'onsite_groups'
    return 'position_only'
SCHEME=['blend',.5,6,.5,1.]
def directions(z,d):
    _,_,mix=summary(z,SCHEME)
    return np.concatenate((z['pred'][1:]-z['pred'][:1],mix[None],d[:5]),0)
def add(t,name,key,e,D,u,weight):
    t.setdefault(name,{}).setdefault(key,[]).append((e,D,u,weight))
def prep(lb,band):
    ds={};levels=[8,16,32,64]
    for dom in ('native','neighborhood'):
        for f in (H/'field_local'/dom/'development').glob('*_'+lb+'.npz'):
            b=int(f.stem.split('_')[2])
            if budget_band(b)!=band:continue
            z=dict(np.load(H/'local_cache'/dom/'development'/f.name));d=np.load(f)['delta']
            add(ds,'sim',(dom,b),z['u']-z['y'],directions(z,d),z['u'],[])
    for arm in ('UR5','R2700','R3100','R3330') if lb=='position_only' else ('KR300-1','KR300-2'):
        for b in levels:
            if budget_band(b)!=band:continue
            for f in sorted((H/'mix_dev').glob(arm+'_'+str(b)+'_*.npz')):
                z=dict(np.load(f));d=dict(np.load(H/'field_dev'/f.name))
                e=z['pred'][0]-z['y'];g=z['group']
                if len(g):
                    _,idx,ct=np.unique(g,return_inverse=True,return_counts=True);w=1./(ct[idx]*len(ct))
                else:w=np.full(len(e),1./len(e))
                add(ds,'real',(arm,b),e,directions(z,d['delta']),d['u'],w)
    return ds
def compact(xs,axis):
    e=np.concatenate([x[0][:,axis] for x in xs]);D=np.concatenate([x[1][:,:,axis] for x in xs],1)
    u=np.concatenate([x[2][:,axis] for x in xs]);w=np.concatenate([x[3] for x in xs])
    return e,D,u,w
def run(args):
    lb,band=args;ds=prep(lb,band);out=[]
    for axis in range(3):
        sim=[compact(v,axis) for v in ds['sim'].values()];real=[compact(v,axis) for v in ds['real'].values()]
        ref=[((np.abs(e)<=.158004).sum(),np.abs(e).sum(),e@e) for e,_,_,_ in sim]
        best=(0.,[-1,0.,0.]);n=0
        for j in range(real[0][1].shape[0]):
            for a in (0.,.03,.1,.25,.5,.75,1.):
                for prior in (0.,.05,.15,.3,.5,.75,1.):
                    if a+prior>1. or (a==0 and j):continue
                    ok=True
                    for (e,D,u,_),(hits,l1,l2) in zip(sim,ref):
                        en=e+a*D[j]-prior*u
                        if (np.abs(en)<=.158004).sum()<hits or np.abs(en).sum()>l1 or en@en>l2:
                            ok=False;break
                    if not ok:continue
                    n+=1
                    rel=[np.log(max(1e-8,np.sum(w*np.abs(e+a*D[j]-prior*u)))/max(1e-8,np.sum(w*np.abs(e)))) for e,D,u,w in real]
                    obj=np.mean(rel)+.6*max(rel)
                    if obj<best[0]:best=(obj,[j,a,prior])
        out.append(dict(axis=axis,rule=best[1],objective=best[0],feasible=n))
    return lb+':'+str(band),out
if __name__=='__main__':
    args=[(lb,b) for lb in ('position_only','onsite_known') for b in range(3)]
    with ProcessPoolExecutor(6) as pool:out=dict(pool.map(run,args))
    (H/'field_selection.json').write_text(json.dumps(out,indent=2));print(out,flush=True)

