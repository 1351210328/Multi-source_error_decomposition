"""Multi-output nominal-link calibration with axis-specific robust observation noise."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from .physical.advanced import design
from .consistency import deviations
def irls(A,Q,y,ridge,mode):
    n=len(y);x=A.reshape(3*n,-1);t=y.ravel()
    B=None;w=np.ones(len(t))
    for i in range(12):
        mat=x.T*w
        gram=mat@x;gram.flat[::len(gram)+1]+=ridge
        B=cho_solve(cho_factor(gram,check_finite=False),mat@t,check_finite=False)
        e=(y-A@B);sig=np.median(np.abs(e),axis=0)+.01
        z=np.abs(e/sig)
        if mode=='student':w=(1/(1+(z/1.8)**2)).ravel().clip(.01,1.)
        else:w=(1/np.maximum(1,z/1.2)).ravel().clip(.015,1.)
    return Q@B
def forecast(public):
    s=public['support'];q=public['query'];y=public['observed'][:,:3].numpy()
    a=design(s,public['reach'],public['rating']);z=design(q,public['reach'],public['rating'])
    ds,dq=deviations(s,q,public['reach']);outputs=[]
    # Independent nominal discrepancy enters as a calibrated coefficient in the unknown position field.
    for j,r,m in ((0,.00008,'huber'),(1,.0003,'student'),(2,.001,'huber')):
        A=np.concatenate([a[j],ds[...,None]],2);Q=np.concatenate([z[j],dq[...,None]],2)
        outputs.append(irls(A,Q,y,r,m))
    return outputs

