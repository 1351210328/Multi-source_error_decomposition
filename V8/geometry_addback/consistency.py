"""Support-only nominal consistency of fixed world and flange offsets."""
import numpy as np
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
