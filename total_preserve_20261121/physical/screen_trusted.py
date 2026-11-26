"""Enumerate a common per-query, per-axis calibration policy on development data only."""
import json,itertools
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch,numpy as np
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.bridge import make_scene
from .. import root_tasks
from ..cache_local import items
from .trusted import landmarks,proposals
H=Path(__file__).resolve().parent.parent
R=np.array([.03,.04,.055,.07,.09,.12,.15,.2,.3,.45,.7,1.,2.,100.])
Z=np.array([8.,6.,5.,4.,3.,2.,1.,.5,0.,-1.])
D=np.array([.1,.2,.3,.45,.65,.85,1.1,1.5,2.,100.])
SH=(len(R),len(Z),len(D));N=int(np.prod(SH))
STEPS=(.25,.5,1.)
def init():
    torch.set_num_threads(1)

@lru_cache(5)
def simulation(domain,sid):
    rec=next(r for r in items(domain,'development') if r['scene_id']==sid)
    if domain=='neighborhood':return data.load(rec)
    r=H/'local_native';k=rec.get('model',rec.get('model_key'));robot=data.read(r/'models'/f'{k}.json');meta=data.read(r/'scenes'/f'{sid}.json')
    with np.load(r/'arrays'/f'{sid}.npz') as z:return make_scene(z,meta,robot)

def public_coords(sc,ix):
    return {k:sc['geom'][k][sc['pose'][ix]] for k in ('q','xyz','quat')}

def bins(vr,vz,vd):
    r=np.searchsorted(R,vr);z=np.searchsorted(-Z,-vz);d=np.searchsorted(D,vd)
    valid=(r<len(R))&(z<len(Z))&(d<len(D))
    return np.ravel_multi_index((r[valid],z[valid],d[valid]),SH),valid

def count(index,x):
    return np.bincount(index,weights=x,minlength=N).reshape(SH).cumsum(0).cumsum(1).cumsum(2)

def acc(batch):
    sums={};baselines={}
    for domain,filename in batch:
        path=Path(filename)
        with np.load(path) as a: z={k:a[k] for k in a}
        if domain!='real' and not z['active']:continue
        if domain=='real':
            arm,b,se=path.stem.split('_');b=int(b)
            p,truth,group=root_tasks.task(arm,'development',b,int(se));s,q=p['support'],p['query']
            stratum=(domain,arm,b);err=z['pred'][0]-z['y']
            row_w=np.full(len(truth),1./len(truth)) if group is None else 1/(len(np.unique(group))*np.bincount(np.unique(group,return_inverse=True)[1])[np.unique(group,return_inverse=True)[1]])
            baselines.setdefault(stratum,0.);baselines[stratum]+=(np.abs(err).mean(1)*row_w).sum()
        else:
            seg=path.stem.split('_');sid='_'.join(seg[:2]);b=int(seg[2]);pr='_'.join(seg[4:]);sc=simulation(domain,sid)
            s,q=public_coords(sc,z['s']),public_coords(sc,z['q'])
            stratum=(domain,pr,b);err=z['u']-z['y']
        idx,w,d=landmarks(s,q,z['groups'])
        for mode in ('local','global'):
            delta,risk,conf=proposals(z['cv'],z['groups'],z['pred'],idx,w,mode)
            for axis in range(3):
                ids,v=bins(risk[:,axis],conf[:,axis],d)
                e=err[v,axis];res=delta[v,axis]
                for step in STEPS:
                    new=e+step*res;k=(mode,step,*stratum)
                    met=[(np.abs(new)-np.abs(e))*row_w[v]/3.] if domain=='real' else [(np.abs(new)<=.158004).astype(float)-(np.abs(e)<=.158004),np.abs(new)-np.abs(e),new**2-e**2,(np.abs(res)>1e-11).astype(float)]
                    st=sums.setdefault(k,np.zeros((3,len(met),*SH)))
                    for j,measure in enumerate(met):st[axis,j]+=count(ids,measure)
    return sums,baselines

def main():
    tasks=[]
    for domain in ('neighborhood','native'):tasks.extend((domain,str(f)) for f in sorted((H/'local_cache'/domain/'development').glob('*.npz')))
    tasks.extend(('real',str(f)) for f in sorted((H/'mix_dev').glob('*.npz')))
    total={};base={}
    with ProcessPoolExecutor(8,initializer=init) as pool:
        for s,ref in pool.map(acc,[tasks[i:i+35] for i in range(0,len(tasks),35)],chunksize=1):
            for k,v in s.items():total.setdefault(k,np.zeros_like(v));total[k]+=v
            for k,v in ref.items():base[k]=base.get(k,0.)+v
    ranked=[]
    for mode,step in itertools.product(('local','global'),STEPS):
        valid=np.ones(SH,bool);activated=np.zeros(SH);real={};adv=[]
        for key,stats in total.items():
            m,t,domain,sub,b=key
            if (m,t)!=(mode,step):continue
            if domain=='real':
                real[(sub,b)]=stats[:,0].sum(0)
            else:
                valid&=np.all(stats[:,0]>=-1e-8,0)&np.all(stats[:,1:3]<=1e-8,(0,1))
                activated+=stats[:,3].sum(0)
        if not real:continue
        ratio=np.stack([(base['real',a,b]+v)/base['real',a,b] for (a,b),v in real.items() if b==64])
        allrat=np.stack([(base['real',a,b]+v)/base['real',a,b] for (a,b),v in real.items()])
        metric=np.log(ratio).mean(0)+.45*np.log(ratio).max(0)+.25*np.log(allrat).mean(0)
        for idx in zip(*np.where(valid)):
            i,j,k=idx;item=dict(mode=mode,step=step,risk=R[i],confidence=Z[j],spacing=D[k],objective=metric[idx],active_sim_axes=activated[idx],dev64={a:float((base['real',a,b]+v[idx])/5) for (a,b),v in real.items() if b==64})
            ranked.append(item)
    ranked.sort(key=lambda a:a['objective']);best=ranked[:8];active=[a for a in ranked if a['active_sim_axes']>0][:8]
    (H/'physical/trusted_dev.json').write_text(json.dumps({'feasible':len(ranked),'nonzero_virtual_rows':len([a for a in ranked if a['active_sim_axes']>0]),'best':best,'active_best':active},indent=2))
    print('feasible',len(ranked),'best',best[:1],'nonzero',active[:1],flush=True)
if __name__=='__main__':main()

