"""Account for measurable nominal-TCP mismatch. Return proposed changes in total XYZ, in mm."""
import numpy as np
import torch
from .consistency import deviations
from rebuild_v7_20261121.training.model import predict
from rebuild_v7_20261121.training.link_residual import pose_groups,subset

def transferred(net,p,base,coefficient=-1.0):
    ds,dq=deviations(p['support'],p['query'],p['reach'])
    if not np.any(ds):return torch.zeros_like(base['total'][:,:3])
    temp=dict(p, observed=p['observed'].clone())
    temp['observed'][:,:3]-=coefficient*torch.from_numpy(ds)
    total=predict(net,temp,refine=False)['total'][:,:3]+coefficient*torch.from_numpy(dq)
    return total-base['total'][:,:3]

def candidates(net,p,b):
    dz=torch.zeros_like(b['total'][:,:3])
    ds,dq=deviations(p['support'],p['query'],p['reach'])
    if not np.any(ds):
        return {k:dz for k in ('fixed','half','cv','cv_xyz','expanded')}
    groups=pose_groups(p['support']['q']);n=len(ds)
    if len(groups)<5:return {k:dz for k in ('fixed','half','cv','cv_xyz','expanded')}
    residual=[];directions=[]
    for f in range(4):
        ix=sum(groups[f::4],[]);train=np.ones(n,dtype=bool);train[ix]=False
        fold=dict(p,support=subset(p['support'],train),query=subset(p['support'],ix),observed=p['observed'][train],angle_mask=p['angle_mask'][train])
        if 'support_extra_variance_mm2' in p:fold['support_extra_variance_mm2']=p['support_extra_variance_mm2'][train]
        bf=predict(net,fold,refine=False)
        d=transferred(net,fold,bf)
        residual.append(fold['observed'].new_tensor(p['observed'][ix,:3].numpy())-bf['total'][:,:3]);directions.append(d)
    r=torch.cat(residual).numpy();d=torch.cat(directions).numpy()
    # Least absolute deviation, directly aligned with axial MAE. The slope is support-only.
    def slope(x,y,upper=1.0):
        v=np.abs(x).ravel();rat=(y/np.where(np.abs(x)>1e-9,x,1)).ravel()
        if v.sum()<1e-8:return 0.
        i=np.argsort(rat)
        return np.clip(rat[i][np.searchsorted(np.cumsum(v[i]),.5*v.sum())],0,upper)
    change=transferred(net,p,b)
    return {'fixed':change,'half':.5*change,'cv':slope(d,r)*change,
            'cv_xyz':change*change.new_tensor([slope(d[:,i],r[:,i]) for i in range(3)]),
            'expanded':slope(d,r,2.)*change}

