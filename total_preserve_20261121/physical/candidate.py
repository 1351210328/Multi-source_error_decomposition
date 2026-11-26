"""Local calibration from public commanded kinematics and measured support positions.

All candidate corrections are deterministic. Each is an alternative estimate of the total
minus the frozen total and can be allocated only to the existing unknown-position field.
"""
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist, pdist
from rebuild_v7_20261121.training.link_residual import pose_groups

SPECS=(
    ('links_fine',.0001,0.,0.),
    ('links_mid',.003,0.,0.),
    ('links_stable',.03,0.,0.),
    ('links_strong',.3,0.,0.),
    ('smooth_mid',.003,.15,1.),
    ('smooth_fine',.0003,.20,1.),
    ('smooth_wide',.001,.20,2.),
    ('smooth_short',.005,.25,.5),
    ('smooth_strong',.01,1.,1.),
    ('smooth_harm',.001,1.,1.7),
)
NAMES=tuple(x[0] for x in SPECS)+('crossfit','crossfit_half')

def coords(x):
    return x.detach().cpu().double().numpy()

def proximal_spread(s):
    k=np.deg2rad(coords(s['q'])[:,:3])
    k=np.unique(np.round(k,5),axis=0)
    if len(k)<3:return np.inf,np.inf
    dif=k[:,None]-k[None,:]
    dist=np.linalg.norm(np.arctan2(np.sin(dif),np.cos(dif)),axis=2)
    upper=dist[np.triu_indices(len(k),1)]
    return tuple(np.quantile(upper,[.5,.9]))

def applicable(s):
    median,p90=proximal_spread(s)
    return median<=np.pi/3 and p90<=2*np.pi/3

def features(row,reach,rating):
    pos=coords(row['p'])/reach;orig=coords(row['origins'])/reach
    axes=coords(row['axes']);fr=coords(row['link_frames'])
    rot=coords(row['fr'])
    lever=pos[:,None]-orig
    bias=np.cross(axes,lever)
    n=len(pos)
    ident=np.broadcast_to(np.eye(3),(n,3,3))
    cols=[ident,np.moveaxis(bias,1,2)]
    # Local translation and rotation of an internal link connection affect TCP position.
    # The base is excluded; the first revolute joint contributes only its axial bias.
    for j in range(1,6):
        orient=fr[:,j]
        direction=orient.transpose(0,2,1)
        cols.extend([orient,np.cross(direction,lever[:,j,None,:]).transpose(0,2,1)])
    cols.append(rot)
    gravity=np.array([0,0,-1.])
    for j in range(6):
        radii=orig[:,j:]-orig[:,j,None]
        tau=np.cross(axes[:,j,None],radii)@gravity
        cols.append(.2*bias[:,j,:,None]*tau[:,None])
    p=pos
    pos_basis=np.einsum('ni,jk->njik',p,np.eye(3)).reshape(n,3,-1)
    # Unknown local Cartesian field may vary with position.
    cols.append(.4*pos_basis)
    load=(coords(row['kg_mask'])*coords(row['kg'])/rating).reshape(n)
    t=np.cross(axes,lever)@gravity
    cols.append((bias*t[:,:,None]*load[:,None,None]).transpose(0,2,1))
    cols.append(.3*load[:,None,None]*ident)
    a=np.deg2rad(coords(row['q']))
    kin=np.concatenate((np.cos(a),np.sin(a)),axis=1)
    return np.concatenate(cols,2),pos,coords(row['quat']),kin,load

def gram_dist(left,right,scale):
    _,x,u,q,m=left;_,xx,uu,qq,mm=right
    return (cdist(x,xx,'sqeuclidean')/scale[0]+np.maximum(0,1.-(u@uu.T)**2)/scale[1]+
            cdist(q,qq,'sqeuclidean')/scale[2]+(m[:,None]-mm[None,:])**2/scale[3])/4.

def smoother(Ksf,Kqf,ds,dq,y,h):
    tag,ridge,kappa,length=h
    if kappa:
        c=np.sqrt(3*np.maximum(ds,0.))/length
        v=np.sqrt(3*np.maximum(dq,0.))/length
        KK=Ksf+kappa*np.kron((1+c)*np.exp(-c),np.eye(3))
        KQ=Kqf+kappa*np.kron((1+v)*np.exp(-v),np.eye(3))
    else:KK=Ksf.copy();KQ=Kqf
    KK.flat[::len(KK)+1]+=ridge
    cf=cho_factor(KK,lower=True,check_finite=False)
    alpha=cho_solve(cf,y.ravel(),check_finite=False)
    return (KQ@alpha).reshape(-1,3),cf,alpha

def predict(public,base):
    s=public['support'];q=public['query'];t=base['total'][:,:3]
    zero=torch.zeros_like(t)
    ans={name:zero for name in NAMES}
    if not applicable(s):return ans
    fs=features(s,public['reach'],public['rating']);fq=features(q,public['reach'],public['rating'])
    n=len(fs[0]);ds=[np.median(pdist(fs[1],'sqeuclidean')),np.median(1.-(fs[2]@fs[2].T)**2),np.median(pdist(fs[3],'sqeuclidean')),.16]
    scales=np.maximum(ds,[.025,.04,.3,.12])
    A=fs[0].reshape(n*3,-1);Q=fq[0].reshape(len(fq[0])*3,-1)
    K=A@A.T;Kq=Q@A.T
    ss=gram_dist(fs,fs,scales);qs=gram_dist(fq,fs,scales)
    y=coords(public['observed'][:,:3]);groups=pose_groups(s['q'])
    # Groups of near-identical commands are scored as units. Grouped deletion removes
    # all masses and arrivals for one pose before estimating its predictive residual.
    groups=[(3*np.array(g)[:,None]+np.arange(3)).ravel() for g in groups]
    pred=[];risks=[]
    for h in SPECS:
        z,cf,a=smoother(K,Kq,ss,qs,y,h);pred.append(z)
        prec=cho_solve(cf,np.eye(len(a)),check_finite=False)
        risk=np.mean([np.abs(np.linalg.solve(prec[np.ix_(ids,ids)],a[ids])).mean() for ids in groups])
        risks.append(risk)
        ans[h[0]]=t.new_tensor(z)-t
    risks=np.array(risks)
    # Average models within uncertainty around the lowest support-only leave-pose-out score.
    w=np.exp(-np.minimum(50,(risks-risks.min())/(.10*risks.min()+.003)))
    w/=w.sum()
    z=t.new_tensor(np.einsum('m,mnd->nd',w,np.array(pred)))
    ans['crossfit']=z-t;ans['crossfit_half']=.5*(z-t)
    return ans

