"""Estimate the unresolved conditional field from support residuals after frozen mechanical contributions."""
import numpy as np,torch
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from rebuild_v7_20261121.training.model import predict
from ..mix import eligible
def axes(s,q,ms,mq,p,a):
    ds=cdist(s['xyz'].numpy(),q['xyz'].numpy(),'sqeuclidean');ang=np.maximum(0.,1.-(s['quat'].numpy()@q['quat'].numpy().T)**2)
    space=np.exp(-.5*ds/p**2-.5*ang/a**2)
    return space+.4*np.exp(-.5*ds/(2*p)**2-.5*ang/(2*a)**2)+.4+.4*(ms[:,None]*mq[None,:])*space+ms[:,None]*mq[None,:]

def variants(net,p,base):
    s=p['support'];q=p['query'];old=base['parts'][:,3,:3].numpy()
    fb=dict(p,query=s);r=predict(net,fb);y=p['observed'][:,:3].numpy()-r['parts'][:,:3,:3].sum(1).numpy()
    ms=r['mass_fraction'].numpy();mq=base['mass_fraction'].numpy()
    feat=np.array([1,np.log(p['reach']/1000),np.log(p['rating'])])
    bound=np.exp(np.clip(feat@net.bound_coef.numpy(),-7,7))
    out={}
    for c in (.5,1.,2.,3.,5.):
        out[f'clip_{c:g}']=np.clip(old,-c*bound,c*bound)-old
    for name,lp,la,no in (('smooth',.25,.5,.02),('wide',.4,.8,.02),('strict',.2,.4,.005),('noise',.3,.6,.1)):
        K=axes(s,s,ms,ms,lp,la);cross=axes(q,s,mq,ms,lp,la)
        K.flat[::len(K)+1]+=no
        cf=cho_factor(K,check_finite=False)
        low=cross@cho_solve(cf,y,check_finite=False)
        out[name]=low-old
        for c in (.7,1.25,2.5):
            b=c*bound
            latent=np.arctanh(np.clip(y/b,-.98,.98))
            out[f'{name}_tanh_{c:g}']=b*np.tanh(cross@cho_solve(cf,latent,check_finite=False))-old
    return out
def correction(net,p,base,policy):
    if not eligible(p):return base,None
    step=policy['step'];d=step*variants(net,p,base)[policy['variant']]
    parts=base['parts'].clone();total=base['total'].clone()
    parts[:,3,:3]+=total.new_tensor(d);total[:,:3]=parts[:,:,:3].sum(1)
    return dict(base,parts=parts,total=total),{'nonzero':int(np.count_nonzero(d))}

