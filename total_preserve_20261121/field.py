"""Re-estimate the unexplained position field using measured support positions minus fixed mechanics."""
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from .physical.advanced import design,estimate
from .mix import eligible
from rebuild_v7_20261121.training.model import predict
NAMES=('field_smooth','field_affine','field_link','field_huber','field_constant','field_prior')
def candidates(net,p,base):
    s=p['support'];q=p['query'];u=base['parts'][:,3,:3].numpy()
    out_s=predict(net,dict(p,query=s))
    r=p['observed'][:,:3].numpy()-out_s['parts'][:,:3,:3].sum(1).numpy()
    def features(row):
        p0=row['xyz'].numpy();quat=row['quat'].numpy();mass=(row['kg']*row['kg_mask']/p['rating']).numpy()
        # qq^T is antipodally invariant.
        rot=np.einsum('ni,nj->nij',quat,quat).reshape(len(quat),16)
        return np.c_[p0,rot,.6*mass]
    F=features(s);Q=features(q)
    sd=cdist(F,F,'sqeuclidean');qd=cdist(Q,F,'sqeuclidean')
    K=np.exp(-sd/1.2);Kq=np.exp(-qd/1.2)
    phi=Kq@cho_solve(cho_factor(K+.035*np.eye(len(r))),r)
    X=np.c_[np.ones(len(F)),F];Xq=np.c_[np.ones(len(Q)),Q]
    affine=Xq@np.linalg.solve(X.T@X+.03*np.eye(X.shape[1]),X.T@r)
    a=design(s,p['reach'],p['rating']);z=design(q,p['reach'],p['rating'])
    link=estimate(a[1],r,z[1],.001,.7)
    robust=estimate(a[0],r,z[0],.0001,.55)
    mu=np.broadcast_to(np.median(r,axis=0),(len(u),3))
    return np.stack([phi-u,affine-u,link-u,robust-u,mu-u,-u])

