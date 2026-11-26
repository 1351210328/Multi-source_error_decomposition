"""Registered higher fidelity local TCP metrology predictors.
The nominal rigid last-joint to TCP vector is estimated on support commands and compared
with the reported command. Corrections apply to the unknown term; no new source is added.
"""
import numpy as np
import torch
from .advanced import design,estimate
from .candidate import applicable,coords

CONFIG={'tcp_static':(.00008,.5,0,1.),'tcp_elastic':(.0003,.55,1,1.),
        'tcp_harmonic':(.003,.65,2,1.),'tcp_shrink':(.0003,.5,1,.5),
        'tcp_fit':(.0001,.55,1,None),'tcp_fit_harmonic':(.003,.65,2,None),
        'tcp_neg':(.0001,.6,1,-1.)}
NAMES=tuple(CONFIG)
def predict(public,base):
    s=public['support'];q=public['query'];t=base['total'][:,:3]
    if not applicable(s):return {k:torch.zeros_like(t) for k in NAMES}
    ds,dq=[design(row,public['reach'],public['rating']) for row in (s,q)]
    y=coords(public['observed'][:,:3]);p=coords(s['p']);o=coords(s['origins'])[:,-1]
    b=np.mean(np.einsum('nij,ni->nj',coords(s['fr']),p-o),axis=0)
    def shift(s):return coords(s['origins'])[:,-1]+coords(s['fr'])@b-coords(s['p'])
    u,v=shift(s),shift(q);out={}
    for k,(ridge,c,j,scale) in CONFIG.items():
        A,Q=ds[j],dq[j]
        if scale is None:
            # The rigid command discrepancy is a scalar calibration covariate.
            A=np.concatenate((A,u[...,None]),axis=2);Q=np.concatenate((Q,v[...,None]),axis=2);scale=0.
        h=scale*v+estimate(A,y-scale*u,Q,ridge,c)
        out[k]=t.new_tensor(h)-t
    return out

