"""Estimate pre-saturation field covariances and robot/scene amplitude priors on training labels only."""
import hashlib,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import nnls
H=Path(__file__).resolve().parent;ROOT=H.parents[2];sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.data.world_data import open_scene,scene_ids
TERMS=[(a,b) for a in [.09,.16,.28,.45,.72,1.2,None] for b in [.25,.45,.7,1.15,None]]
def observed_scale(sc):
 t=np.array(sc._cfg['installation_translation_scene_mm'])
 q=np.array(sc._cfg['joint_offset_deg'])*np.pi/180*sc._model['reach_reference_mm']
 return np.sqrt(np.mean(t*t)+np.mean(q*q))
def fit_scene(sid):
 sc=open_scene(sid,'train');a=sc._arrays();p=sc._rows.pose;m=sc._rows.mass
 u=a['source_position_mean_mm'][:,3];u0=np.empty((200,3));u1=u0.copy()
 i0=np.flatnonzero(m==m.min());i1=np.flatnonzero(m==m.max());u0[p[i0]]=u[i0];u1[p[i1]]=u[i1]
 _,idx=np.unique(p,return_index=True)
 dp=u1-u0;prod=u1*u0;ctr=prod-prod.mean(0)
 slope=(ctr*(dp-dp.mean(0))).sum(0)/(np.square(ctr).sum(0)+1e-40)
 intercept=dp.mean(0)-slope*prod.mean(0)
 amp=np.sqrt(np.abs(intercept/(slope+1e-40)))
 amp=np.maximum(amp,np.max(np.abs(u),axis=0)*(1+1e-9))
 z=np.arctanh(np.clip(u0/amp,-.999999,.999999))
 b=np.median(np.arctanh(np.clip(u1/amp,-.999999,.999999))-z,axis=0)/.5
 pos=a['target_position_mm'][idx]/sc._model['reach_reference_mm'];q=a['target_orientation_wxyz'][idx]
 rng=np.random.default_rng(int(sid[-12:],16));n=2048;l=rng.integers(200,size=n);r=rng.integers(200,size=n);r[:160]=l[:160]
 pool=rng.integers(200,size=(800,16));s=l[160:960];score=np.square(pos[s,None,:]-pos[pool]).sum(-1)+.5*(1-np.square(np.einsum('ni,nki->nk',q[s],q[pool])));r[160:960]=pool[np.arange(800),score.argmin(1)]
 dt=np.square(pos[l]-pos[r]).sum(-1);dq=np.maximum(0,1-np.square((q[l]*q[r]).sum(-1)))
 feat=np.stack([np.exp((0 if a is None else -.5*dt/a**2)+(np.zeros(n) if b is None else -.5*dq/b**2)) for a,b in TERMS],1)
 target=(z[l]*z[r]).mean(1)
 return feat.T@feat,feat.T@target,sc.model,amp,b,len(m),observed_scale(sc)
def main():
 ids=sorted(scene_ids('train'));gram=0.;rhs=0.;params=[];count=0
 with ProcessPoolExecutor(24) as pool:
  for A,b,model,amp,beta,n,scale in pool.map(fit_scene,ids,chunksize=3):
   gram+=A;rhs+=b;params.append((model,amp,beta,scale));count+=n
 L=np.linalg.cholesky(gram+np.eye(len(TERMS))*np.trace(gram)/len(TERMS)*1e-7)
 w,_=nnls(L.T,np.linalg.solve(L,rhs),maxiter=10000)
 prior={}
 for model in sorted({p[0] for p in params}):
  pp=[p for p in params if p[0]==model];av=np.stack([p[1] for p in pp]);sc=np.array([p[3] for p in pp])
  design=np.c_[np.ones(len(sc)),np.log(sc)];coef=np.linalg.lstsq(np.repeat(design,3,axis=0),np.log(av.ravel()),rcond=None)[0]
  sd=np.std(np.log(av)-((design@coef)[:,None]))
  beta=np.array([p[2] for p in pp])
  prior[model]={'coef':coef.tolist(),'sigma_log_amp':float(sd),'beta_sd':float(np.sqrt(np.mean(beta*beta))),'count':len(pp)}
 rec={'scene_count':len(ids),'total_physical_training_rows':count,'model_count':len(prior),'training_id_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
      'pose_covariance_terms':[[a,b,float(v)] for (a,b),v in zip(TERMS,w) if v>1e-9],'amplitude_prior':prior,
      'true_source_training':'recover tanh amplitude and globally shared mass slope per scene axis from paired simulation TRAIN mean labels, estimate spatial covariance from 2048 train pose pairs/scene via PSD nonnegative moment fit'}
 dest=H/'priors.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n');os.replace(tmp,dest)
 print(len(ids),count,rec['pose_covariance_terms'],flush=True)
if __name__=='__main__':main()
