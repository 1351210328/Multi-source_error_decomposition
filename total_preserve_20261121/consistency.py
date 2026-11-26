"""Regress the discrepancy between two available nominal TCP representations."""
import numpy as np
import torch
from .root_tasks import task
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.bridge import subsets,episode,stable

def deviations(s,q,reach):
    def terms(r):
        fr=r['fr'].numpy();a=r['p'].numpy()-r['origins'].numpy()[:,-1]
        I=np.broadcast_to(np.eye(3),(len(fr),3,3))
        H=np.concatenate((I,fr),2)
        return a,H
    base,As=terms(s);query,Aq=terms(q)
    center=np.linalg.lstsq(As.reshape(-1,6),base.ravel(),rcond=1e-7)[0]
    ds=base-As@center;dq=query-Aq@center
    # Five parts per million of arm reach is below external positioning tolerance
    # and above routine float/round-trip variation in nominal geometry.
    tol=5e-6*reach
    def soft(x):
        norm=np.linalg.norm(x,axis=1,keepdims=True)
        return x*(1-tol/np.maximum(norm,tol))
    return soft(ds),soft(dq)
def describe(p):
    s,q=deviations(p['support'],p['query'],p['reach'])
    return np.round([np.sqrt(np.mean(s*s)),np.sqrt(np.mean(q*q)),np.max(np.abs(q))],5).tolist()
if __name__=='__main__':
    torch.set_num_threads(1)
    for name in ('UR5','R2700','R3100','R3330','KR300-1','KR300-2'):
        p,y,g=task(name,'development',64,17);print(name,describe(p),flush=True)
    for r in data.split('development')[::27]:
        sc=data.load(r);s,q=subsets(sc,64,123)[0];p,_=episode(sc,s,q,'position_only');print(r['model'],describe(p))

