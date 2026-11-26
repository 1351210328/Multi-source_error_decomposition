"""MAP mechanical update under a bounded smooth residual field, conditioned on public support."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.linalg import cholesky,cho_solve
from inverse_mechanics import make_rows,exact,jacobian
from geometry import relative_wxyz,qlog

H=Path(__file__).resolve().parent
P=H.parent/'geometry_prior'
PRIOR=json.loads((P/'prior.json').read_bytes())
FIELD=json.loads((H.parents[2]/'experiments/source_identification_v6/sentinel_field/universal/continuous_priors.json').read_bytes())['deployed_prior']
def update(public,state):
    if state is None:return None
    info,z=state
    records=public['support']
    u=make_rows(public,records,z,info['names'])
    r=u['reach'];p=u['rating'];N=len(records)
    def arr(a):return a.detach().cpu().numpy()
    old=arr(z);free=~arr(info['known'])
    if not free.any():return state
    reg=np.array([1.,np.log(r/1000.),np.log(p)])
    scales=np.exp(reg@np.array(PRIOR['coefficients']))
    scale=scales[np.asarray(PRIOR['index'])]
    m=len(info['names'])
    mu=np.r_[np.array(PRIOR['standardized_mean'])*scale,np.full(m,.25)]
    C=np.zeros((len(old),len(old)));C[:18,:18]=scale[:,None]*np.array(PRIOR['standardized_covariance'])*scale[None,:]
    C[18:,18:]=.034*(np.eye(m)*(1+.65/max(m-1,1))-.65/max(m-1,1))
    I=np.linalg.inv(C+1e-7*np.eye(len(old)))
    basis=arr(jacobian(u,info,z))[:,:,free]
    nominal=arr(exact(u,info,z).sum(1))
    residual=np.array([s['total_position_error_mm'] for s in records])-nominal[:,:3]
    J=basis[:,:3,:]
    present=[i for i,s in enumerate(records) if s['actual_orientation_wxyz']['observed_mask']]
    if present:
        target=qlog(relative_wxyz(z.new_tensor([records[i]['actual_orientation_wxyz']['value'] for i in present]),u['quat'][present]))*r
        jr=basis[present,3:,:].reshape(-1,free.sum());dr=(arr(target)-nominal[present,3:]).ravel()
        rr=jr.T@jr/(.012**2);rb=jr.T@dr/(.012**2)
    else:rr=0.;rb=0.
    pos=arr(u['p'])*1000/r;quat=arr(u['quat']);mass=old[18:][arr(u['tok'])]
    dp=np.square(pos[:,None]-pos[None,:]).sum(2);dq=np.maximum(0,1-np.square(quat@quat.T))
    G=np.zeros((N,N))
    for a,b,w in FIELD['pose_covariance_terms']:
        G+=w*np.exp((-.5*dp/a**2 if a else 0.)+(-.5*dq/b**2 if b else 0.))
    G+=FIELD['beta_sd']**2*np.outer(mass,mass)
    # Empirical latent field can be less smooth than this working prior.
    G+=.012*np.eye(N)
    F=cholesky(G,lower=True,check_finite=False)
    precision=I[free][:,free]+rr;linear=(I@(old-mu))[free]-rb
    tau=max(float(scales[4])*float(PRIOR['unknown_rms_scale']),.04)
    Ap=np.full(3,1.75*tau)
    def value(x):
        d=x[:-3];eta=x[-3:];gaps=np.exp(eta)
        e=residual-np.einsum('ncf,f->nc',J,d)
        idx=np.argmax(np.abs(e),axis=0);idx2=np.arange(3)
        ext=e[idx,idx2];A=np.abs(ext)+gaps+.01
        v=e/A;one=1.-v*v;w=np.arctanh(v)
        lam=cho_solve((F,True),w,check_finite=False)
        penalty=np.log(A/Ap)/.75
        cost=.5*(w*lam).sum()+np.log(A*one).sum()+.5*penalty@penalty+.5*d@precision@d+linear@d
        vgrad=(lam-2*v)/one
        egrad=vgrad/A
        gradA=(N-(vgrad*v).sum(0)+penalty/.75)/A
        egrad[idx,idx2]+=np.sign(ext)*gradA
        grad=np.r_[precision@d+linear-np.einsum('nc,ncf->f',egrad,J),gradA*gaps]
        return cost,grad
    x0=np.r_[np.zeros(free.sum()),np.log(np.maximum(.15*tau,Ap-np.abs(residual).max(0)))]
    # Heterogeneous mechanical coordinates are whitened in the local posterior metric.
    weight=1./np.sqrt(np.diag(precision)+(np.einsum('ncf,ncf->f',J,J)/(tau*tau+.02)))
    unit=np.r_[np.maximum(weight,1e-7),np.ones(3)]
    lo=np.full(len(old),-np.inf);hi=-lo;lo[12:]=0.;hi[18:]=2.
    lb=np.r_[(lo[free]-old[free])/unit[:-3],np.full(3,-8.)]
    ub=np.r_[(hi[free]-old[free])/unit[:-3],np.full(3,5.)]
    def fun(v):
        l,g=value(v*unit);return l,g*unit
    result=minimize(fun,x0/unit,method='L-BFGS-B',jac=True,bounds=list(zip(lb,ub)),options={'maxiter':65,'ftol':2e-8,'maxls':25})
    if not np.isfinite(result.fun) or result.fun>=value(x0)[0]:return state
    final=old.copy();final[free]+=result.x[:-3]*unit[:-3]
    return info,z.new_tensor(final)

