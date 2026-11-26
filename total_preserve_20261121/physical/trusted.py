"""Per-query uncertainty and per-axis local gain estimates from held-out measured supports."""
import numpy as np
from scipy.spatial.distance import cdist
from ..mix import eligible,evidence

def landmarks(s,q,groups):
    # Symmetric joint chord, normalized XYZ and nominal attitude distances in task coordinates.
    def f(r):
        a=np.deg2rad(r['q'].numpy());return np.c_[np.cos(a),np.sin(a)],r['xyz'].numpy(),r['quat'].numpy()
    a,x,u=f(s);b,z,v=f(q)
    ds=cdist(a,a,'sqeuclidean')/6+cdist(x,x,'sqeuclidean')+np.maximum(0,1-(u@u.T)**2)
    dq=cdist(b,a,'sqeuclidean')/6+cdist(z,x,'sqeuclidean')+np.maximum(0,1-(v@u.T)**2)
    labels=np.unique(groups);anchors=np.array([np.flatnonzero(groups==i)[0] for i in labels])
    same=groups[:,None]==groups[None,:]
    ds[same]=np.inf;spacing=np.maximum(np.median(np.min(ds,axis=1)),.001)
    dg=dq[:,anchors];idx=np.argsort(dg,axis=1)[:,:min(len(anchors),12)]
    distances=np.take_along_axis(dg,idx,axis=1)
    scale=np.maximum(distances[:,-1:],spacing)
    weight=np.exp(-2*distances/scale);weight/=weight.sum(1,keepdims=True)
    return idx,weight,np.sqrt(np.maximum(0,distances[:,0]/spacing))

def proposals(cv,groups,pred,idx,weight,mode='local'):
    # group loss: model x unique held-out support pose x world axis
    loss=np.stack([np.mean(np.abs(cv[:,groups==g,:]),1) for g in np.unique(groups)],axis=1)
    global_risk=loss.mean(1)[:,None]
    if mode=='global':risk=np.broadcast_to(global_risk,(len(loss),len(idx),3))
    else:risk=.4*global_risk+.6*np.einsum('mhka,hk->mha',loss[:,idx],weight)
    prior=np.ones((len(loss),1,1));prior[0]=2.
    score=prior/(risk+.01)**4;w=score/score.sum(0,keepdims=True)
    # Approximate conditional variance of grouped gain, with each command pose a single unit.
    mix=np.einsum('mqa,mqka->qka',w,loss[:,idx])
    g=loss[0,idx]-mix;av=np.einsum('qka,qk->qa',g,weight)
    sdev=np.sqrt(np.einsum('qka,qk->qa',(g-av[:,None])**2,weight))
    eff=1/(weight**2).sum(1)
    conf=av/(.007+sdev/np.sqrt(eff[:,None]))
    scale=np.sum(w*risk,axis=0)
    delta=np.sum(w*(pred-pred[:1]),axis=0)
    return delta,scale,conf

def correction(net,p,base,policy):
    if not eligible(p):return base,None
    pred,cv,g=evidence(net,p,base);idx,w,d=landmarks(p['support'],p['query'],g)
    delta,risk,conf=proposals(cv,g,pred,idx,w,policy['mode'])
    active=(d[:,None]<=policy['spacing'])&(conf>=policy['confidence'])&(risk<=policy['risk'])
    step=policy.get('step',1.)
    if not active.any():return base,None
    parts=base['parts'].clone();total=base['total'].clone()
    delta=step*np.where(active,delta,0.);parts[:,3,:3]+=total.new_tensor(delta)
    total[:,:3]=parts[:,:,:3].sum(1)
    return dict(base,parts=parts,total=total),dict(changed_coordinate_count=int(active.sum()))

