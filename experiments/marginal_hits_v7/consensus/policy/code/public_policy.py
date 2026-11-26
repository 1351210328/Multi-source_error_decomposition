"""Deterministic public bins and one zero-sum physical action per mechanical source."""
import numpy as np
GAINS=np.array([-1.,-.5,-.25,.25,.5,1.],dtype='f')
CUT=np.array([-.92,-.72,-.52,-.32,-.16,-.05,.05,.16,.32,.52,.72,.92])
SIZE=np.array([.03,.08,.15,.25,.40,.65,1.,1.6,2.6,4.,7.,12.])
SIGNED=np.r_[-SIZE[::-1],0.,SIZE]
def bins(v,x):return np.searchsorted(x,v,side='right').astype('u1')
def features(dx,groups,s):
    c=groups[:,s,0];d=groups[:,s,1]%16
    f=[c%3,(c//3)%2,(c//6)%2,(c//12)%2,(c//24)%2,(c//48)%2,d%4,(d//4)%2,d//8]
    v=dx[:,s].astype('d')
    if s==0:
        # Every split is constant for all commands in the same support context.
        for j in (1,2,3):
            vec=v[:,:,j]
            f.extend([bins(np.linalg.norm(vec,axis=1),SIZE),*[bins(x,SIGNED) for x in vec.T]])
        ratio=np.sum(v[:,:,1]*v[:,:,2],axis=1)/(1e-6+np.linalg.norm(v[:,:,1],axis=1)*np.linalg.norm(v[:,:,2],axis=1))
        f.append(bins(ratio,CUT))
    else:
        base=v[:,:,0];mag=np.linalg.norm(base,axis=1);f.append(bins(mag,SIZE))
        for vec in base.T:f.append(bins(vec,SIGNED))
        for j in (2,3,4):
            cross=np.sum(base*v[:,:,j],axis=1)/(mag*mag+1e-12)
            f.extend([bins(cross,CUT),bins(np.linalg.norm(v[:,:,j],axis=1),SIZE)])
        # Orientation of the parent's physical response in world coordinates.
        for x in base.T:f.append(bins(x/(mag+1e-9),CUT))
    return np.column_stack(f).astype('u1')
def actions(x,tree):
    ids=np.ones(len(x),dtype='i4')
    for _ in range(6):
        f=tree[ids,0];cut=tree[ids,1];active=f>=0
        if not np.any(active):break
        keep=np.nonzero(active)[0]
        ids[keep]=2*ids[keep]+(x[keep,f[keep]]>cut[keep]).astype('i4')
    return tree[ids,2]
def correction(dx,grp,trees):
    ds=np.zeros(dx.shape[:3],dtype='f')
    for s in range(3):
        a=actions(features(dx,grp,s),trees[s]);sel=np.flatnonzero(a>0);sub=a[sel]-1
        ds[sel,s]=dx[sel,s,:,sub//6]*GAINS[sub%6,None]
    return ds

