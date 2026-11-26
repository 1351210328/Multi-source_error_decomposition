"""Development-only physically structured hypotheses for a TCP residual prior."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.transform import Rotation
from baselines import dh,design_ur
from real_data import *
def matrices(q,p):
    T,orig,axes=dh(q);orig/=1000
    ids=len(q);I=np.eye(3)
    rot=np.tile(I,(ids,1,1));children=[]
    for j in range(6):
        rz=Rotation.from_euler('z',q[:,j,None],degrees=True).as_matrix()
        rx=Rotation.from_euler('x',[90,0,0,90,-90,0][j],degrees=True).as_matrix()
        rot=rot@rz@rx;children.append(rot.copy())
    rel=p/1000
    J=np.cross(axes,rel[:,None]-orig)
    A=design_ur(q,p)
    grav=[]; cyc=[]; encoded=[]
    for j in range(6):
        jac=J[:,j]
        for k in range(j,6):
            anchor=orig[:,k]-orig[:,j]
            directions=np.concatenate([anchor[:,:,None],children[k]],axis=2)
            tau=np.cross(axes[:,j,None,:],directions.transpose(0,2,1))[:,:,-1]
            grav.append(jac[:,:,None]*tau[:,None])
        for h in (1,2):
            modes=np.stack([np.sin(h*np.deg2rad(q[:,j])),np.cos(h*np.deg2rad(q[:,j]))],axis=1)
            (cyc if h==1 else encoded).append(jac[:,:,None]*modes[:,None])
    return [A,np.concatenate(grav,axis=-1),np.concatenate(cyc,axis=-1),np.concatenate(encoded,axis=-1)],T
def solve(q,p,y,ns,labels):
    cols,T=matrices(q,p)
    n=len(q);a=cols[0].reshape(3*n,-1)
    kernels=[c.reshape(3*n,-1)@c[:ns].reshape(3*ns,-1).T for c in cols]
    x=p/1000; center=x[:ns].mean(0); x=x-center
    i,j=np.triu_indices(3);poly=np.c_[np.ones(n),x,x[:,i]*x[:,j]]
    kernels.append(np.kron(poly@poly[:ns].T,np.eye(3)))
    uu=np.c_[np.sin(np.deg2rad(q)),np.cos(np.deg2rad(q)),p/1000]
    u=(uu-uu[:ns].mean(0))/np.maximum(.1,uu[:ns].std(0))
    d=((u[:,None,:]-u[None,:ns,:])**2).sum(-1);med=np.median(d[:ns][np.triu_indices(ns,1)])
    kernels.extend(np.kron(np.exp(-d/med*mult),np.eye(3)) for mult in (1,.25))
    output=[]
    for family,weights in labels:
        for noise in [.001,.01,.04,.15]:
            V=sum(w*c for w,c in zip(weights,kernels) if w)
            L,lower=cho_factor(V[:3*ns]+noise*np.eye(3*ns),lower=True)
            sol=cho_solve((L,lower),y[:ns].flatten())
            rawres=y[:ns].flatten()
            score=rawres@sol + 2*np.log(L.diagonal()).sum()
            pred=V[3*ns:]@sol
            metrics_=metrics(y[ns:],pred.reshape(-1,3))
            output.append({'family':family,'noise':noise,'negLogEvidence':float(score),'macro_mae':metrics_['macro_mae']})
    return output
if __name__=='__main__':
    raw=read_records()['UR5']; m=frozen_manifest()['UR5']; dev=m['partitions']['development']; scores=[]
    specs=[('geom',[1,0,0,0,0,0,0]),('hyb',[1,0,0,0,0,.05,0]),('gravity',[1,1,0,0,0,0,0]),('eccentric',[1,0,1,0,0,0,0]),('both',[1,1,1,0,0,0,0]),('metrology',[1,.3,.3,0,1,0,0]),('met+kern',[1,.3,.3,0,1,.1,0]),('lowbw',[1,.3,.3,0,1,0,3]),('full',[1,1,1,.3,3,0,1]),('highflex',[1,10,3,1,3,0,1])]
    for seed in SEEDS:
        ids=m['support_order'][str(seed)]+dev
        q,p,y=(np.array([raw[k][s] for k in ids]) for s in ('q','p','y'))
        scores+= [dict(s,seed=seed) for s in solve(q,p,y,64,specs)]
    path=BASE/'logs'/'residual_prior_development.json'
    path.write_text(json.dumps(scores,indent=1)+'\n')
    for name,_ in specs:
        vals=[np.mean([r['macro_mae'] for r in scores if r['family']==name and r['noise']==noise]) for noise in [.001,.01,.04,.15]]
        print(name,np.round(vals,4))
    evidence_chosen=[min([r for r in scores if r['seed']==s],key=lambda r:r['negLogEvidence']) for s in SEEDS]
    print('support-only evidence choices',[(s['family'],s['noise']) for s in evidence_chosen],np.mean([x['macro_mae'] for x in evidence_chosen]))
