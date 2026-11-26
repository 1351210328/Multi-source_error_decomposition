"""Support-conditioned robust calibration of internal connection and gravity effects."""
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from .candidate import applicable,features,coords
from rebuild_v7_20261121.training.link_residual import pose_groups

CONFIG={
    'rigid_mini':(.00005,.5,False),
    'rigid':(.0005,.6,False),
    'rigid_mid':(.005,.6,False),
    'distributed':(.0003,.55,True),
    'distributed_mid':(.003,.65,True),
    'distributed_wide':(.025,.75,True),
    'distributed_lsq':(.0015,8.,True),
    'elastic':(.003,.65,'harmonic'),
}
NAMES=tuple(CONFIG)+('adaptive','adaptive_half')

def design(row,reach,rating):
    b=features(row,reach,rating)[0]
    n=len(b);axes=coords(row['axes']);orig=coords(row['origins'])/reach
    lever=coords(row['p'])[:,None]/reach-orig
    child=np.concatenate([coords(row['link_frames'])[:,1:],coords(row['fr'])[:,None]],1)
    grav=np.array([0.,0.,-1.])
    add=[]
    for j in range(6):
        jac=np.cross(axes[:,j],lever[:,j]);axis=axes[:,j,None,None]
        # Revolute static gravity torque from any unknown constant internal COM vector.
        tau=np.cross(axis,np.swapaxes(child[:,j:],-1,-2))@grav
        add.append(.13*jac[:,:,None]*tau.reshape(n,1,-1))
    leg=np.deg2rad(coords(row['q']))
    harmonics=(np.einsum('nk,ij->nikj',np.concatenate((np.sin(leg),np.cos(leg)),axis=1),np.eye(3)).reshape(n,3,-1))
    return b,np.concatenate([b,*add],2),np.concatenate([b,*add,.18*harmonics],2)

def estimate(D,Y,z,ridge,c):
    x=D.reshape(-1,D.shape[2]);y=Y.ravel();n=len(Y)
    ww=np.ones(n)
    K=x@x.T if len(y)<=len(x.T) else None
    for epoch in range(6 if c<4 else 1):
        wr=ww.repeat(3)
        if K is not None:
            kk=K.copy();kk.flat[::len(kk)+1]+=ridge/wr
            beta=x.T@cho_solve(cho_factor(kk,check_finite=False),y,check_finite=False)
        else:
            xw=x.T*wr
            kk=xw@x
            kk.flat[::len(kk)+1]+=ridge
            beta=cho_solve(cho_factor(kk,check_finite=False),xw@y,check_finite=False)
        err=np.linalg.norm(Y-D@beta,axis=1)
        ww=np.minimum(1., c*np.maximum(np.median(err),.001)/np.maximum(err,1e-7)).clip(.002,1.)
    return z@beta

def predict(public,base):
    s=public['support'];t=base['total'][:,:3]
    if not applicable(s):return {k:torch.zeros_like(t) for k in NAMES}
    ds,dq=[design(row,public['reach'],public['rating']) for row in (s,public['query'])]
    groups=pose_groups(s['q']);y=coords(public['observed'][:,:3]);n=len(y)
    out={};risks=[];total=[]
    for name,(ridge,c,rich) in CONFIG.items():
        j=2 if rich=='harmonic' else int(rich)
        A=ds[j];Q=dq[j]
        z=estimate(A,y,Q,ridge,c);total.append(z);out[name]=t.new_tensor(z)-t
        losses=[]
        for fold in range(min(5,len(groups))):
            given=groups[fold::min(5,len(groups))]
            qidx=np.concatenate(given);train=np.ones(n,dtype=bool);train[qidx]=False
            pred=estimate(A[train],y[train],A[qidx],ridge,c)
            start=0
            for g in given:
                losses.append(np.mean(np.abs(pred[start:start+len(g)]-y[g])))
                start+=len(g)
        risks.append(np.mean(losses))
    risks=np.asarray(risks);w=np.exp(-np.minimum(50.,(risks-risks.min())/(.10*risks.min()+.002)));w/=w.sum()
    z=t.new_tensor(np.einsum('m,mnd->nd',w,np.asarray(total)))-t
    out['adaptive']=z;out['adaptive_half']=.5*z
    return out

