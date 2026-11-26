"""Learn a positive semidefinite pose/load kernel from simulation source labels in TRAIN only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
import numpy as np
from scipy.optimize import nnls
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.data.world_data import scene_ids,open_scene
# Each feature is a positive semidefinite covariance on translation, rotations and load tokens.
TERMS=[(a,b,m) for a in (.12,.32,.80,1.80,None) for b in (.32,.75,None) for m in (0,1)]
def moments(sid):
    scene=open_scene(sid,'train');u=scene._arrays()
    pos=u['target_position_mm']/scene._model['reach_reference_mm']
    q=u['target_orientation_wxyz'];source=u['source_position_mean_mm'][:,3,:]
    tags=scene._rows.mass
    n=len(q);rng=np.random.default_rng(int(sid[-12:],16))
    # Include exact self covariance, load-only pairs, local neighbours and random poses.
    a=rng.integers(n,size=1024);b=rng.integers(n,size=1024)
    b[:128]=a[:128]
    by_pose={i:np.flatnonzero(scene._rows.pose==i) for i in np.unique(scene._rows.pose)}
    for j in range(128,384):b[j]=rng.choice(by_pose[scene._rows.pose[a[j]]])
    jj=np.arange(384,768);pool=rng.integers(n,size=(len(jj),12));left=a[jj]
    dist=((pos[left,None,:]-pos[pool])**2).sum(2)+.35*(1-(q[left,None,:]*q[pool]).sum(2)**2)
    b[jj]=pool[np.arange(len(jj)),dist.argmin(1)]
    d=((pos[a]-pos[b])**2).sum(1);o=(1-(q[a]*q[b]).sum(1)**2).clip(0,1)
    same=(tags[a]==tags[b]);X=np.stack([np.exp(-((d/(2*ls**2)) if ls else 0.)-((o/(2*lo**2)) if lo else 0.))* (same if m else np.ones(len(a))) for ls,lo,m in TERMS],1)
    y=(source[a]*source[b]).mean(1)
    # Scale by model nominal reach as a public proxy for machine scale, not by this
    # scene's realised unknown amplitude. This preserves the between-scene DC term.
    scale=1/max(float(scene._model['reach_reference_mm'])/1000,.35)**2
    return X.T@X*scale,X.T@y*scale,int(n),float(np.square(source).mean()*scale)
def main():
    ids=sorted(scene_ids('train'));A=np.zeros((len(TERMS),len(TERMS)));b=np.zeros(len(TERMS));n=0
    with ProcessPoolExecutor(20) as pool:
        for gram,rhs,size,_ in pool.map(moments,ids,chunksize=5):A+=gram;b+=rhs;n+=size
    L=np.linalg.cholesky(A+np.eye(len(b))*A.trace()/len(b)*1e-6)
    w,_=nnls(L.T,np.linalg.solve(L,b),maxiter=5000)
    w=w/w.sum()
    out=dict(terms=TERMS,weights=w.tolist(),scene_count=len(ids),raw_rows=n,pair_samples=len(ids)*1024,
             training_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),method='nonnegative regularized covariance moment regression, no scene IDs in prediction, orientation kernel uses quaternion-projector distance')
    (H/'learned_kernel.json').write_text(json.dumps(out,indent=2))
    # A sibling module can be snapshotted alongside the released checkpoint.
    (H/'code/kernel_weights.py').write_text('TERMS = '+repr([(a,b,m,float(v)) for (a,b,m),v in zip(TERMS,w) if v>1e-8])+'\n')
    print(len(ids),n,[(t,round(v,3)) for t,v in zip(TERMS,w) if v>.01],flush=True)
if __name__=='__main__':main()

