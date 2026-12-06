"""First-order position-only field observation audit on the held Train structures."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import norm
from src.models.ger_v0.probability import matern32
from src.models.ger_probability.geometry import amplitude, describe
from src.model_competition.gp_cv import BUDGETS


def posterior(q, xyz, field, s, u, sd):
    # H_i acts in mm/rad at the nominal base-frame TCP. No orientation observation.
    eye=np.broadcast_to(np.eye(3),(len(s),3,3))
    H=np.concatenate((eye,np.cross(eye,xyz[s,None,:]*1000).transpose(0,2,1)),axis=2)
    z=(H@field[s,0,:,None]).ravel()
    h=H*sd
    obs=(matern32(cdist(q[s],q[s]),1.)[:,:,None,None]*np.einsum("iac,jbc->ijab",h,h)).transpose(0,2,1,3).reshape(len(z),-1)
    obs.flat[::len(obs)+1]+=1e-10*obs.diagonal().mean()
    cross=(matern32(cdist(q[s],q[u]),1.)[:,:,None,None]*h[:,None,:,:]*sd).transpose(0,2,1,3).reshape(len(z),-1)
    lhs=solve_triangular(np.linalg.cholesky(obs),np.column_stack((z,cross)),lower=True)
    mean=lhs[:,1:].T@lhs[:,0]
    update=lhs[:,1:].T@lhs[:,1:]
    prior=np.kron(matern32(cdist(q[u],q[u]),1.),np.diag(sd**2))
    return [(rho*mean,prior-rho**2*update) for rho in (1.,.3)]


def scores(mean,cov,target,units,draws,reference):
    units=np.tile(units,len(target))
    err=(target.ravel()-mean)/units
    k=cov/np.outer(units,units)
    l=np.linalg.cholesky(k)
    residual=solve_triangular(l,err,lower=True)
    nll=.5*(np.log(2*np.pi)+np.mean(residual**2))+np.log(np.diag(l)).mean()
    samples=draws@l.T
    rms=lambda a: np.sqrt(np.mean(a*a,axis=1))
    es=np.mean(rms(samples-err))-.5*np.mean(rms(samples[:8]-samples[8:]))
    a,b=np.triu_indices(len(target),1)
    sample=samples.reshape(16,len(target),6)
    e=err.reshape(-1,6)
    vs=np.mean((np.abs(e[a]-e[b])**.5-np.mean(np.abs(sample[:,a]-sample[:,b])**.5,axis=0))**2)
    width=(2*norm.ppf(.975)*np.sqrt(np.diag(cov))).reshape(-1,2,3)
    delta=(cov-reference).reshape(len(target),6,len(target),6)
    index=np.arange(len(target))
    marginal=delta[index,:,index,:]
    frob=[np.sqrt(np.mean(np.sum(marginal[:,j:j+3,j:j+3]**2,axis=(1,2)))) for j in (0,3)]
    return [nll,es,vs,np.mean(np.abs(err)<=norm.ppf(.975)*np.sqrt(np.diag(k))),
            *width.mean((0,2)),*np.quantile(width,.9,axis=(0,2)),*frob]


NAMES=("joint_nll","es","vs","coverage95","width_t","width_r","p90_width_t","p90_width_r",
       "empirical_reference_marginal_frobenius_mm2","empirical_reference_marginal_frobenius_rad2")


def measure(i, data, law, rule, population, empirical, units):
    q,xyz,field=(data[k][i] for k in ("all_q","xyz","all_r"))
    x=q/(data["limits"][i]*np.array(law["length"]))
    canonical=amplitude(rule,data["canonical"][i,0])
    out=np.zeros((3,13,2,len(NAMES)))
    for side in range(2):
        query=data["queries"][i,side]
        for b,n in enumerate(BUDGETS):
            s=np.unique(data["support"][i,side,:n])
            rows=np.union1d(s,query[query>=0])
            old=amplitude(law["amplitudes"]["A2"],describe(q[rows],xyz[rows])[0])
            for j,u in enumerate(data["blocks"][i,side]):
                reference=posterior(x,xyz,field,s,u,np.repeat(empirical,3))
                draws=np.random.default_rng([731,i,side,j]).normal(size=(16,len(u)*6))
                for c,sd in enumerate((old,canonical,population)):
                    both=posterior(x,xyz,field,s,u,sd)
                    for t,(mu,cov) in enumerate(both):
                        out[c,b,t]+=.25*np.array(scores(mu,cov,field[u,t],units,draws,reference[t][1]))
    return out
