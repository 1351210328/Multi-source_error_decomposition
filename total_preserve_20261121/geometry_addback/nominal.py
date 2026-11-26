"""Compare internal kinematic perturbations and world-coordinate distortion on support commands."""
import numpy as np
from .direct import pose_groups
from ..consistency import deviations
def design(s,reach):
    p=s['p'].numpy()/reach
    frame=s['link_frames'].numpy()
    o=s['origins'].numpy()/reach
    fr=s['fr'].numpy()
    eye=np.broadcast_to(np.eye(3),fr.shape)
    y=(s['p'].numpy()-s['origins'].numpy()[:,-1])
    shared=np.concatenate((eye,fr),axis=2)
    # World affine discrepancy, such as a scale, rotation or shear of the reference.
    aff=np.einsum('ij,nk->nijk',np.eye(3),p-p.mean(0)).reshape(len(p),3,9)
    world=np.concatenate((shared,aff),2)
    # A small connection displacement and rotation has the TCP displacement
    # R dt + (R dw) x (p - o_j), using only the five internal connections.
    kin=[shared]
    for j in range(1,6):
        F=frame[:,j];lev=p-o[:,j]
        rot=np.cross(F.transpose(0,2,1),lev[:,None,:]).transpose(0,2,1)
        kin.extend((F,rot))
    return y,shared,world,np.concatenate(kin,2)
def errors(s,reach):
    ds,_=deviations(s,s,reach)
    if not np.any(ds):return None
    gs=pose_groups(s['q']);ng=len(gs)
    if ng<8:return None
    # Each distinct support pose has equal influence when some poses have more repeats.
    x=s['q'].numpy();pt=s['p'].numpy();fr=s['fr'].numpy().reshape(len(x),9)
    ids=np.array([min(g,key=lambda i:tuple(np.r_[x[i],pt[i],fr[i]])) for g in gs]);y,shared,global_ref,links=design(s,reach)
    ys=y[ids];fits=[]
    for D in (shared,global_ref,links):
        F=D[ids];res=np.empty_like(ys)
        for k in range(4):
            te=np.arange(ng)%4==k;X=F[~te].reshape(-1,F.shape[-1]);t=ys[~te].ravel()
            # Shared offset and tool coefficients are unpenalized. Remaining terms
            # have an isotropic ridge to stabilize directions poorly excited by the support.
            penalty=np.full(X.shape[1],1e-4);penalty[:6]=1e-10
            coef=np.linalg.solve(X.T@X+np.diag(penalty),X.T@t)
            res[te]=ys[te]-F[te]@coef
        fits.append(np.sqrt(np.mean(res**2)))
    return np.array(fits)
def gate(p):
    if bool(p['mask'].any() or p['angle_mask'].any()):return False
    e=errors(p['support'],p['reach'])
    return e is not None and e[2]+5e-6*p['reach']<min(e[0],e[1])

