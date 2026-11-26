"""Real-only comparators fitted per support set. Every evaluation split is explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from real_data import BASE, ROBOTS, BUDGETS, SEEDS, read_records, frozen_manifest, metrics

def dh(q):
    q=np.deg2rad(np.atleast_2d(q))
    transforms=np.broadcast_to(np.eye(4),(len(q),4,4)).copy()
    origins,axes=[],[]
    for i,(d,a,alpha) in enumerate(zip([89.159,0,0,109.15,94.65,82.3],[0,-425.,-392.25,0,0,0],[90,0,0,90,-90,0])):
        origins.append(transforms[:,:3,3].copy());axes.append(transforms[:,:3,2].copy())
        c,s=np.cos(q[:,i]),np.sin(q[:,i]);ca,sa=np.cos(np.deg2rad(alpha)),np.sin(np.deg2rad(alpha))
        A=np.tile(np.eye(4),(len(q),1,1));A[:,0,0]=c;A[:,0,1]=-s*ca;A[:,0,2]=s*sa;A[:,0,3]=a*c;A[:,1,0]=s;A[:,1,1]=c*ca;A[:,1,2]=-c*sa;A[:,1,3]=a*s;A[:,2,1]=sa;A[:,2,2]=ca;A[:,2,3]=d
        transforms=transforms@A
    return transforms,np.stack(origins,axis=1),np.stack(axes,axis=1)

def design_ur(q,p):
    T,o,z=dh(q)
    rel=(p[:,None,:]-o)/1000.
    # Each coefficient is shared across all poses; perturbations in parent-relative
    # body coordinates generate translational and rotational screw fields.
    ori=np.tile(np.eye(3),(len(q),1,1))
    features=[ori.copy(),T[:,:3,:3]]
    for i in range(6):
        for j in range(3):
            ax=ori[:,:,j]
            features.extend([ax[:,:,None], np.cross(ax,rel[:,i])[:,:,None]])
        rotvec = np.zeros((len(q),3));rotvec[:,2]=q[:,i]
        from scipy.spatial.transform import Rotation
        rz=Rotation.from_rotvec(np.deg2rad(rotvec)).as_matrix()
        rx=Rotation.from_euler('x',[90,0,0,90,-90,0][i],degrees=True).as_matrix()
        ori=ori@rz@rx
    return np.concatenate(features,axis=2)

def simple_predict(code, q, p, y, qs, ps):
    n=len(q)
    zr=np.deg2rad(np.vstack([q,qs]))
    desc=np.concatenate([np.sin(zr),np.cos(zr),np.vstack([p,ps])/(1000 if code=='UR5' else 3000)],axis=1)
    mean=desc[:n].mean(axis=0);std=np.maximum(desc[:n].std(axis=0),.10)
    x=(desc-mean)/std
    dist=((x[:,None,:]-x[None,:n,:])**2).sum(axis=-1)
    med=np.median(dist[:n][np.triu_indices(n,1)]); K=np.exp(-dist/np.maximum(med,1e-6))
    y0=y.mean(axis=0)
    def ridge(k,noise):
        return y0 + k[n:] @ np.linalg.solve(k[:n]+np.eye(n)*noise, y-y0)
    predictions={'zero':np.zeros_like(ps),'mean':np.tile(y0,(len(qs),1)),'kernel_ridge':ridge(K,0.01),'linear_ridge':ridge(x@x[:n].T/x.shape[1],0.03)}
    if code=='UR5':
        A=design_ur(np.vstack([q,qs]),np.vstack([p,ps]))
        design=A[:n].reshape(3*n,-1)
        D=design.shape[-1]
        weights=np.linalg.solve(design.T@design+.05*np.eye(D),design.T@y.reshape(-1))
        predictions['geometric_ridge']=A[n:]@weights
        kres=np.kron(K,np.eye(3)); full = A.reshape(-1,D)@design.T + .05*kres
        combined=full[3*n:]@np.linalg.solve(full[:3*n]+.03*np.eye(3*n),y.reshape(-1))
        predictions['hybrid_ridge']=combined.reshape(-1,3)
    return predictions

def evaluate_simple(split):
    if split != 'development':
        raise ValueError('Locked comparisons run in a separate approved freeze.')
    raw=read_records();manifest=frozen_manifest();entries=[]
    for code in ROBOTS:
        items=raw[code];ids=manifest[code]['partitions'][split]
        def matrix(ids,key):return np.stack([items[k][key] for k in ids])
        qc,pc,yc=[matrix(ids,key) for key in ('q','p','y')]
        for seed in SEEDS:
            for n in BUDGETS:
                sup=manifest[code]['support_order'][str(seed)][:n]
                sy=matrix(sup,'y')
                results=simple_predict(code,matrix(sup,'q'),matrix(sup,'p'),sy,qc,pc)
                for method,pred in results.items():
                    entries.append({'robot':code,'method':method,'budget':n,'seed':seed,'query_split':split,'n':len(ids),'metrics':metrics(yc,pred)})
    dest=BASE/'logs'/f'statistical_{split}.json'
    dest.write_text(json.dumps(entries,indent=1)+'\n')
    for code in ROBOTS:
        for method in sorted({e['method'] for e in entries if e['robot']==code}):
            vals=[e['metrics']['macro_mae'] for e in entries if e['robot']==code and e['method']==method and e['budget']==64]
            print(code,method,f'{np.mean(vals):.4f}')
if __name__=='__main__':
    evaluate_simple('development')
