"""Site-specific total-position regression, fit entirely on current support observations.

The support loss is held-pose MAE. Each candidate jointly fits nominal geometry
and a pose/load residual. The four-source predictor is separately controlled by
the release gate. Returned totals are candidates, not attributions.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import torch

@dataclass(frozen=True)
class Expert:
    geometry: str
    ridge: float
    flex: float
    cutoff: float
    gp: float
    noise: float

# Geometric prior magnitudes are in metres (levers) and dimensionless (rotations).
# Pose kernels and regression coefficients are estimated on the current support only.
EXPERTS=(
    Expert('full',3e-4,.08,.5,0.,0.),
    Expert('full',1e-3,.03,1.,0.,0.),
    Expert('full',1e-4,.2,2.,0.,0.),
    Expert('flex',1e-3,.08,.6,0.,0.),
    Expert('restricted',1e-4,.08,.6,0.,0.),
    Expert('full',3e-4,.08,1.,1.,.025),
    Expert('full',3e-4,.08,1.,1.8,.006),
    Expert('restricted',1e-3,.08,1.,.5,.02),
    Expert('restricted',1e-4,.08,1.,1.8,.006),
    Expert('restricted',1e-3,.03,1.,3.,.005),
    Expert('local',1e-3,.05,1.,1.,.025),
    Expert('local',1e-3,.05,1.,3.,.005),
)

def arr(t):
    return t.detach().cpu().double().numpy()

def groups(q):
    parent=list(range(len(q)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for a,b in cKDTree(q).query_pairs(.5,p=np.inf):
        parent[root(a)]=root(b)
    bins={}
    for i in range(len(q)):bins.setdefault(root(i),[]).append(i)
    return sorted(bins.values(),key=lambda g:min(tuple(q[i]) for i in g))

def design(packed):
    a,b=packed['support'],packed['query']
    def col(k):return np.concatenate((arr(a[k]),arr(b[k])))
    p=col('p')/1000.;q=col('q');axis=col('axes');o=col('origins')/1000.
    f=col('link_frames');ending=col('fr');ns=len(a['q']);n=len(q)
    rs=float(packed['reach'])/1000.;rating=float(packed['rating'])
    eye=np.broadcast_to(np.eye(3),(n,3,3))
    observed=col('kg_mask').astype(bool)
    kg=col('kg');mg=col('group')
    known_mass=kg[:ns][observed[:ns]]
    center=float(known_mass.mean()) if len(known_mass) else 0.
    amount=np.where(observed,(kg-center)/rating,0.)
    # Uniform scale independent of ordering or numerical identity of any anonymous group.
    # Unseen test-only load groups receive the global mean residual.
    present=[x for x in np.unique(mg[:ns]) if x>=0 and np.count_nonzero(mg[:ns]==x)>=2]
    labelled=np.asarray([mg==x for x in present],float).T if present else np.zeros((n,0))
    t=np.deg2rad(q);sine=np.concatenate((np.sin(t),np.cos(t)),axis=1)
    feat=np.concatenate((sine,p/max(rs,.01),col('quat')),axis=1)
    # Sign invariant angular chord via target orientation matrix derived from quaternion.
    from scipy.spatial.transform import Rotation
    orient=Rotation.from_quat(col('quat')[:,[1,2,3,0]]).as_matrix().reshape(n,9)
    metric=np.c_[sine/np.sqrt(6.),p/max(rs,.01),.35*orient]
    # Every candidate uses only public nominal FK, no actual joint state.
    jac=np.cross(axis,p[:,None]-o)
    z=[eye, jac.transpose(0,2,1),ending]
    base=np.concatenate(z,axis=2)
    z=[base]
    for j in range(1,6):
        u=f[:,j].transpose(0,2,1)
        z.extend((f[:,j],np.cross(u,(p-o[:,j])[:,None]).transpose(0,2,1)))
    full=np.concatenate(z,axis=2)
    flex=[]
    for j in range(6):
        yr=jac[:,j]
        for k in range(j,6):
            R=(f[:,k+1] if k<5 else ending)
            levers=np.concatenate(((o[:,k]-o[:,j])[:,:,None],R),axis=2).transpose(0,2,1)
            torque=-np.cross(axis[:,j,None],levers)[:,:,2]
            flex.append(yr[:,:,None]*torque[:,None])
    gravity=np.concatenate(flex,axis=2)
    # The true payload COM can be unavailable. Endpoint torque and unknown constant
    # gravity moments receive distinct fit coefficients.
    load=-jac[:,:,2,None]*jac
    load=load.transpose(0,2,1)
    mfeatures=[amount]
    if labelled.shape[1]>1:
        mfeatures+=list((.25*labelled).T)
    load_basis=np.concatenate([load*v[:,None,None] for v in mfeatures],axis=2)
    return dict(full=full,base=base,gravity=gravity,load=load_basis,
                m=amount,group=mg,geom=metric,xyz=p,angles=q,observed=arr(packed['observed'])[:,:3],ns=ns)

def features(ctx,ex,train):
    geom=ctx['base'] if ex.geometry=='restricted' else ctx['full']
    if ex.geometry=='local':
        mu=ctx['geom'][train].mean(0)
        Z=ctx['geom']-mu
        _,s,V=np.linalg.svd(Z[train],full_matrices=False)
        k=min(4,len(s))
        u=np.clip((Z@V[:k].T)/(s[:k]/np.sqrt(len(train))+.03),-8,8)
        terms=np.column_stack([np.ones(len(Z)),u,.2*u*u,ctx['m'],u*ctx['m'][:,None]])
        return np.einsum('ik,ab->iabk',terms,np.eye(3)).reshape(len(Z),3,-1)
    return np.concatenate((geom,ex.flex*ctx['gravity'],.7*ctx['load']),axis=2)
    
def distance(ctx,i,j):
    d=cdist(ctx['geom'][i],ctx['geom'][j],metric='sqeuclidean')
    return d

def estimate(ctx,ex,i,j):
    y=ctx['observed'][i];n=len(i)
    if len(j)==0:return np.empty((0,3))
    D=features(ctx,ex,i)
    A=D[i];B=D[j]
    if ex.gp:
        d=distance(ctx,i,i);nz=d[d>1e-10]
        scale=max(np.median(nz) if nz.size else 1.,1.e-4)*ex.gp**2
        def gram(ii,jj,x):
            kern=np.exp(-.5*x/scale)
            m=ctx['m']
            ag=ctx['group'][ii,None];bg=ctx['group'][jj][None]
            return kern*(1.+3*m[ii,None]*m[jj][None]+.12*((ag==bg)&(ag>=0)))
        K=gram(i,i,d)
        L=cho_factor(K+ex.noise*np.eye(n),lower=True)
        Aw=solve_triangular(L[0],A.reshape(n,-1),lower=True).reshape(A.shape)
        yw=solve_triangular(L[0],y,lower=True)
        ridge=ex.ridge/ex.noise
    else:
        Aw=A;yw=y;ridge=ex.ridge
    X=Aw.reshape(3*n,-1); v=yw.flatten();w=np.ones(n)
    for _ in range(1 if ex.gp or ex.geometry=='local' else 5):
        wx=np.sqrt(w.repeat(3));F=wx[:,None]*X;g=wx*v
        if len(g)<F.shape[1]:
            beta=F.T@cho_solve(cho_factor(F@F.T+ridge*np.eye(len(g))),g)
        else:
            beta=cho_solve(cho_factor(F.T@F+ridge*np.eye(F.shape[1])),F.T@g)
        err=np.linalg.norm(y-A@beta,axis=1)
        w=np.clip(ex.cutoff*max(np.median(err),.01)/np.maximum(err,.001),.025,1.)
    out=B@beta
    if ex.gp:
        out+=gram(j,i,distance(ctx,j,i))@cho_solve(L,y-A@beta)
    return out

def forecast(public, policy='soft', details=False):
    ctx=design(public)
    n=ctx['ns'];indices=np.arange(n);grp=groups(ctx['angles'][:n]);y=ctx['observed']
    if len(grp)<3:
        chosen=np.array([0]);losses=np.full(len(EXPERTS),np.nan);weights=np.ones(1)
    else:
        cv=np.empty((len(EXPERTS),n,3))
        for f in range(min(4,len(grp))):
            v=np.concatenate(grp[f::min(4,len(grp))])
            train=np.setdiff1d(indices,v)
            for k,ex in enumerate(EXPERTS):cv[k,v]=estimate(ctx,ex,train,v)
        obs_loss=np.abs(cv-y).mean(2)
        losses=np.stack([obs_loss[:,g].mean(1) for g in grp]).mean(0)
        if policy=='hard':
            chosen=np.array([np.argmin(losses)]);weights=np.ones(1)
        else:
            num={'soft':3,'mean5':5}[policy]
            chosen=np.argsort(losses)[:num]
            odds=-6*np.log(np.maximum(losses[chosen],1e-9))
            weights=np.exp(odds-odds.max());weights=weights/weights.sum()
    qid=np.arange(n,len(ctx['angles']))
    result=sum(float(w)*estimate(ctx,EXPERTS[k],indices,qid) for k,w in zip(chosen,weights))
    return (result,losses,chosen,weights) if details else result

def predict(public):
    import json
    from pathlib import Path
    selected=json.loads(Path(__file__).with_name('selection.json').read_bytes())['policy']
    return torch.as_tensor(forecast(public,selected),dtype=torch.float64)

