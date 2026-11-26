"""Original sealed GP formula with continuous priors passed explicitly; prediction never reads robot type."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import cholesky,cho_solve,solve_triangular
from scipy.spatial.distance import cdist
H=Path(__file__).resolve().parent
PRIORS=json.loads((H/'continuous_priors.json').read_bytes())
NODES,WEIGHTS=np.polynomial.hermite.hermgauss(9)
WEIGHTS/=np.sqrt(np.pi)
def geometry(pos1,rot1,pos2,rot2,terms):
 d=cdist(pos1,pos2,'sqeuclidean')
 u=np.maximum(0,1-np.square(rot1@rot2.T))
 result=np.zeros_like(d)
 for a,b,w in terms:
  result+=w*np.exp((0 if a is None else -.5*d/a**2)+(0 if b is None else -.5*u/b**2))
 return result
def scale_prior(scene,prior):
 robot=scene['robot_nominal']
 t=np.asarray(scene['installation_translation_mm']['value'])
 j=np.deg2rad(scene['joint_offset_deg']['value'])*robot['reach_reference_mm']
 strength=np.sqrt(np.mean(t*t)+np.mean(j*j))
 if strength<=0:raise ValueError("outside positive mechanical scale training domain")
 x=np.log([strength,robot['reach_reference_mm']/1000,robot['rated_payload_kg']])
 if not np.isfinite(x).all():raise ValueError("invalid continuous geometry inputs")
 z=(x-prior['standard_center'])/prior['standard_scale']
 return np.exp(prior['coef'][0]+np.dot(prior['coef'][1:],z)),prior['sigma_log_amp'],prior['beta_sd']
def fit_predict(scene,sp,sq,sm,sy,qp,qq,qm,prior=None):
 if prior is None:prior=PRIORS['deployed_prior']
 terms=prior['pose_covariance_terms']
 # sp, qp are world positions divided by nominal reach; queries do not interact with each other.
 a_prior,sigma,b=scale_prior(scene,prior)
 k=geometry(sp,sq,sp,sq,terms)+b*b*np.outer(sm,sm)
 diag=np.arange(len(sm))
 uq,rev=np.unique(np.c_[qp,qq,qm],axis=0,return_inverse=True)
 cross=geometry(sp,sq,uq[:,:3],uq[:,3:7],terms)+b*b*np.outer(sm,uq[:,7])
 kdiag=sum(v[2] for v in terms)+b*b*uq[:,7]**2
 out=[]
 for axis in range(3):
  y=sy[:,axis];ma=max(np.max(np.abs(y)),.018)
  # Integrate over positive amplitudes; use the same log-spaced grid for all support sizes.
  lo=np.log(ma*1.0002+.001);hi=max(lo+.75,np.log(a_prior)+2.6*sigma)
  logs=np.linspace(lo,hi,20);fits=[]
  for la in logs:
   amp=np.exp(la);frac=np.clip(y/amp,-.999999,.999999);z=np.arctanh(frac)
   der=1./(amp*(1-frac*frac));noise=.009
   g=k.copy();g[diag,diag]+=(noise*der)**2+1e-7
   fac=cholesky(g,lower=True,check_finite=False)
   sol=cho_solve((fac,True),z,check_finite=False)
   logw=-.5*(z@sol+((la-np.log(a_prior))/sigma)**2)-np.log(fac[diag,diag]).sum()+np.log(der).sum()
   fits.append((logw,amp,fac,sol))
  weights=np.exp(np.array([a[0] for a in fits])-max(f[0] for f in fits));weights/=weights.sum()
  weights[weights<.003*weights.max()]=0;weights/=weights.sum()
  pred=np.zeros(len(uq))
  for w,(_,amp,fac,sol) in zip(weights,fits):
   if w==0:continue
   z=cross.T@sol
   tmp=solve_triangular(fac,cross,lower=True,check_finite=False)
   v=np.sqrt(2*np.maximum(0,kdiag-(tmp*tmp).sum(0)))
   pred+=w*amp*(np.tanh(z[:,None]+v[:,None]*NODES)@WEIGHTS)
  out.append(pred[rev])
 return np.stack(out,axis=1)
