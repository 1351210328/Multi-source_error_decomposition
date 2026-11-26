"""Physical measurement-chain candidates: projected scale, affine and central projective distortion.
All hypotheses are development explorations; labels solely from actual support sets."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v001'))
from candidate_priors import matrices
from robust_prior import fit
from real_data import read_records,frozen_manifest,SEEDS,metrics
from scipy.spatial.transform import Rotation
from collections import defaultdict
raw=read_records()['UR5'];m=frozen_manifest()['UR5'];scores=defaultdict(list)
for seed in SEEDS:
    ids=m['support_order'][str(seed)]+m['partitions']['development'];n=64
    q,p,ori,y=(np.stack([raw[k][s] for k in ids]) for s in ('q','p','rotvec','y'))
    zs,T=matrices(q,p); D=np.concatenate([zs[0],zs[1]*.08],axis=-1)
    x=(p-p[:n].mean(0))/1000;I=np.tile(np.eye(3),(len(p),1,1))
    gap=p-T[:,:3,3]
    RR=Rotation.from_rotvec(ori).as_matrix()
    gap_r=Rotation.from_matrix(RR@T[:,:3,:3].transpose(0,2,1)).as_rotvec()*1000
    pol=x[:,:,None]*x[:,None,:]
    aff=np.einsum('nij,nk->nijk',I,x).reshape(len(p),3,9)
    local=np.einsum('nji,nj->ni',RR,gap)
    def hat(u):
        z=np.zeros(len(u));a,b,c=u.T
        return np.stack((z,-c,b,c,z,-a,-b,a,z),axis=-1).reshape(len(u),3,3)
    features={'affine':aff,'projective':pol,'stereo':np.concatenate([aff,pol],axis=-1),'nominal_gap':np.concatenate([gap[:,:,None],hat(gap_r)],axis=-1),'nominal_ori_tool':(RR-T[:,:3,:3])*1000,'link_gap':np.concatenate([zs[2],gap[:,:,None],hat(gap_r)],axis=-1),'calibration':np.concatenate([aff,pol,gap[:,:,None],hat(gap_r)],axis=-1),'range':np.concatenate([x*np.linalg.norm(x,axis=1,keepdims=True),x*x],axis=1).reshape(len(x),3,2),'robust_geometry':np.empty((len(x),3,0)),'stereo+nominalgap':np.concatenate([aff,pol,(RR-T[:,:3,:3])*1000,gap[:,:,None]],axis=-1)}
    for name,feat in features.items():
        for amplitude in [.02,.1,.4,1.]:
            DD=np.concatenate([D,feat*amplitude],axis=-1)
            estimate=fit(DD,y,n,.0003,.5,-1,0)
            scores[(name,amplitude)].append(metrics(y[n:],estimate)['macro_mae'])
out=Path(__file__).resolve().parent/'logs'/'metrology_exploration.json'
out.write_text(json.dumps([{'features':k[0],'amplitude':k[1],'development_macro_mae_mm':v} for k,v in scores.items()],indent=1)+'\n')
for k in sorted(scores,key=lambda k:np.mean(scores[k]))[:12]:print(k,round(np.mean(scores[k]),6),np.round(scores[k],4))
