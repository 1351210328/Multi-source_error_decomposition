"""Empirical-Bayes constrained mechanical posterior from public support observations only."""
import json
from pathlib import Path
import torch
from inverse_mechanics import make_rows,initial,exact,jacobian,bounded_step
from geometry import qlog,relative_wxyz
H=Path(__file__).resolve().parent
PRIOR=json.loads((H/'prior.json').read_bytes())
KERNEL=json.loads((H/'kernel.json').read_bytes())
def complete(d):
 return bool(torch.as_tensor(d.get('observed_mask',0)).all())
def active(public):
 s=public['scene'];return not all(complete(s[key]) for key in ('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm'))
def group_key(public):
 ang=sum(bool(r['actual_orientation_wxyz']['observed_mask']) for r in public['support'])
 n=len(public['support']);return (2 if ang>=4 else 0)+(1 if n>=64 else 0)
def fit(public,completion):
 ref=torch.zeros((),dtype=torch.float64);rows=public['support'];s=public['scene'];nom=s['robot_nominal']
 info=initial(public,completion,ref);z=info['theta'].clone();names=info['names']
 u=make_rows(public,rows,ref,names);r=u['reach'];p=u['rating'];N=len(rows)
 if not u['geometry'] or info['known'].all():return None
 m=len(names);new=ref.new_tensor
 reg=torch.tensor([1.,torch.log(new(r/1000.)),torch.log(new(p))],dtype=ref.dtype)
 scales=torch.exp(reg@new(PRIOR['coefficients']));unit=scales[new(PRIOR['index']).long()]
 mu=new(PRIOR['standardized_mean'])*unit
 cov=(unit[:,None]*unit[None,:])*new(PRIOR['standardized_covariance'])
 fullcov=torch.zeros((18+m,18+m),dtype=ref.dtype);fullcov[:18,:18]=cov
 # Exchangeable load groups. The training population has five commanded loads per installation.
 av=.25;mass_var=.034
 mass_cov=torch.eye(m,dtype=ref.dtype)*mass_var
 if m>1:mass_cov+=(-.65*mass_var/(m-1))*(torch.ones_like(mass_cov)-torch.eye(m,dtype=ref.dtype))
 fullcov[18:,18:]=mass_cov
 precision=torch.linalg.inv(fullcov+.0000001*torch.eye(len(z),dtype=ref.dtype))
 mu=torch.cat((mu,new([av]*m)))
 pos=new([o['total_position_error_mm'] for o in rows])
 val=[i for i,o in enumerate(rows) if o['actual_orientation_wxyz']['observed_mask']]
 measured=qlog(relative_wxyz(new([rows[i]['actual_orientation_wxyz']['value'] for i in val]),u['quat'][val]))*r if val else None
 dpos=torch.cdist(u['p']*1000/r,u['p']*1000/r)**2; dori=(1-(u['quat']@u['quat'].T).square()).clamp_min(0)
 tokens=u['tok'][:,None]==u['tok'][None,:]
 gram=torch.zeros_like(dpos)
 for (a,b,eq),wt in zip(KERNEL['terms'],KERNEL['weights']):
  if wt<=1e-9:continue
  e=torch.zeros_like(dpos)
  if a is not None:e-=dpos/(2*a*a)
  if b is not None:e-=dori/(2*b*b)
  gram+=wt*e.exp()*(tokens if eq else 1.)
 gram*=float((scales[4]*PRIOR['unknown_rms_scale'])**2)
 L=torch.linalg.cholesky(gram+max(.012**2,.0003*float(scales[4]**2))*torch.eye(N,dtype=ref.dtype))
 osig=.010
 def obj(q,pred):
  er=torch.linalg.solve_triangular(L,pos-pred[:,:3],upper=False)
  return er.square().sum()+(q-mu)@precision@(q-mu)+(((measured-pred[val,3:])/osig).square().sum() if val else 0.)
 # Start with the frozen public completion, then relinearize the nonlinear measurement model.
 for k in range(4):
  y=exact(u,info,z).sum(1);prev=obj(z,y);J=jacobian(u,info,z)
  x=torch.linalg.solve_triangular(L,J[:,:3].reshape(N,-1),upper=False).reshape(-1,len(z))
  residual=torch.linalg.solve_triangular(L,pos-y[:,:3],upper=False).flatten()
  gram0=x.T@x+precision;rhs=x.T@residual-precision@(z-mu)
  if val:
   rot=J[val,3:].reshape(-1,len(z))/osig;gram0+=rot.T@rot;rhs+=rot.T@((measured-y[val,3:]).flatten()/osig)
  target=bounded_step(gram0,rhs,z,info['known']);best=z;score=prev
  for blend in (1.,.35,.1):
   candidate=z+(target-z)*blend
   if (candidate-z).abs().max()<2e-7:break
   after=obj(candidate,exact(u,info,candidate).sum(1))
   if after<score:best,score=candidate,after;break
  step=(best-z).abs().max();z=best
  if step<2e-5:break
 return info,z

def known_positions(public,state):
 if state is None:return None
 info,z=state;u=make_rows(public,public['query'],z,info['names'])
 return exact(u,info,z)[:,:,:3]
