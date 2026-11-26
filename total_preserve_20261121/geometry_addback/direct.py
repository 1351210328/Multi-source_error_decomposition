"""Historical support-conditioned direct geometry in the reconstructed public six-axis schema.

total() returns the pre-local-kernel direct expert, a total position vector in mm.
By default it reproduces the archived shared shrinkage parameters. clean_total()
uses only architecture defaults, with no learned legacy weights. Both refit every
installation's 135 geometry coefficients from its measured supports.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch
from scipy.spatial import cKDTree

from .geometry_prior import GeometryPrior
from rebuild_v7_20261121.training.geometry import skew
from rebuild_v7_20261121.training.link_residual import subset

HERE=Path(__file__).resolve().parent

def pose_groups(q):
    x=q.detach().cpu().double().numpy()
    parent=list(range(len(x)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    tree=cKDTree(np.remainder(x,360.0),boxsize=360.0)
    for a,b in tree.query_pairs(.5,p=np.inf):
        parent[root(a)]=root(b)
    bins={}
    for i in range(len(x)):
        bins.setdefault(root(i),[]).append(i)
    def rank(indices):
        canonical=min(tuple(round((float(v)+180)%360-180,7) for v in x[i]) for i in indices)
        return sha256(repr(canonical).encode('ascii')).digest()
    return sorted(bins.values(),key=rank)

def heldout_public(packed,folds=3):
    """Yield support-held indices and public tasks without held observations in inputs."""
    groups=pose_groups(packed['support']['q'])
    if len(groups)<2:return
    nf=min(folds,len(groups))
    if nf<2:raise ValueError('At least two folds are required')
    for f in range(nf):
        held=sum(groups[f::nf],[])
        train=torch.ones(len(packed['observed']),device=packed['observed'].device,dtype=torch.bool)
        train[held]=False
        task=dict(packed,support=subset(packed['support'],train),query=subset(packed['support'],held),observed=packed['observed'][train],angle_mask=packed['angle_mask'][train])
        if 'support_extra_variance_mm2' in packed:
            task['support_extra_variance_mm2']=packed['support_extra_variance_mm2'][train]
        yield held,task

@lru_cache(maxsize=2)
def settings(legacy):
    from math import log
    defaults={'log_ridge':log(.0003),'log_flex':log(.08),'log_cutoff':log(.5),'log_affine':log(.1)}
    coeffs={k:float(torch.tensor(v,dtype=torch.float32).double().exp()) for k,v in defaults.items()}
    model=GeometryPrior()
    iterations=12
    if legacy:
        doc=json.loads((HERE/'coefficients.json').read_bytes())
        values=doc['values']
        iterations=doc['iterations']
        coeffs={k:float(np.exp(values['direct.'+k])) for k in defaults}
        model.load_state_dict({k:torch.as_tensor(values['block_prior.'+k],dtype=torch.float32) for k in model.state_dict()})
    return coeffs,model.eval().requires_grad_(False),iterations

def design(row,center,coeffs):
    p=row['p'].double()/1000
    axes=row['axes'].double();origins=row['origins'].double()/1000
    before=row['link_frames'].double()
    q=row['q'].double()
    count=len(p)
    ident=torch.eye(3,dtype=p.dtype,device=p.device).expand(count,3,3)
    # Landmarks and screw axes are already expressed in the declared world.
    # Any constant change of a joint's three-column local basis is orthogonal.
    # Isotropic ridge and grouped covariance are unchanged under these rotations.
    k=skew(axes[:,-1]);angle=torch.deg2rad(q[:,-1,None,None])
    after_last=(ident+angle.sin()*k+(1-angle.cos())*(k@k))@before[:,-1]
    children=torch.cat((before[:,1:],after_last[:,None]),dim=1)
    static=[ident];flex=[]
    for j in range(6):
        lever=p-origins[:,j]
        dirs=before[:,j].transpose(-1,-2)
        rot=torch.cross(dirs,lever[:,None,:].expand_as(dirs),dim=-1)
        static.extend((before[:,j],rot.transpose(-1,-2)))
        jac=torch.cross(axes[:,j],lever,dim=-1)
        for m in range(j,6):
            d=torch.cat(((origins[:,m]-origins[:,j])[:,:,None],children[:,m]),dim=-1).transpose(1,2)
            torque=-torch.cross(axes[:,j,None,:].expand_as(d),d,dim=-1)[:,:,2]
            flex.append(jac[:,:,None]*torque[:,None,:])
    static.append(after_last)
    affine=torch.einsum('ij,nk->nijk',ident[0],p-center).flatten(2)
    return torch.cat((*static,coeffs['log_flex']*torch.cat(flex,-1),coeffs['log_affine']*affine),-1)

def fit(matrix,observed,ridge,cutoff,iterations):
    x=matrix.flatten(0,1);y=observed.flatten()
    n=len(observed);w=x.new_ones(n)
    eye=torch.eye(x.shape[1],dtype=x.dtype,device=x.device)
    for i in range(iterations):
        wr=w.repeat_interleave(3)
        if x.shape[0]<=x.shape[1]:
            k=x@x.T+torch.diag(ridge/wr)
            beta=x.T@torch.linalg.solve(k,y)
        else:
            k=x.T@(wr[:,None]*x)+ridge*eye
            beta=torch.linalg.solve(k,x.T@(wr*y))
        magnitude=(observed-matrix@beta).square().mean(-1).clamp_min(1e-24).sqrt()
        scale=(torch.quantile(magnitude,.5)/.889).clamp_min(.001)
        if i+1<iterations:
            w=(cutoff*scale/magnitude).clamp(max=1,min=1e-6)
    return dict(beta=beta,support_weights=w,scale_mm=scale)

def apply(packed,legacy=True,internal_only=False):
    s=packed['support'];q=packed['query']
    if not len(s['q']):raise ValueError('Direct geometry requires a measured support')
    if not len(q['q']):return packed['observed'].new_empty((0,3))
    cc,prior,n_iters=settings(legacy)
    y=packed['observed'][:,:3].double()
    center=(s['p'].double()/1000).mean(0)
    a=design(s,center,cc);b=design(q,center,cc)
    if internal_only:
        # Suppress all first-connection infinitesimal angular displacements in
        # both support solves and the query matrix, before shrinkage is fitted.
        a[:,:,6:9]=0.
        b[:,:,6:9]=0.
    base=fit(a,y,cc['log_ridge'],cc['log_cutoff'],n_iters)
    nominal=(b@base['beta']).float()
    scale,_=prior.scales(a,base,y.new_tensor(cc['log_ridge']))
    if scale is None:return nominal.double()
    group=prior.labels(a);altered=fit(a*scale[group],y,cc['log_ridge'],cc['log_cutoff'],n_iters)
    estimated=(b@(altered['beta']*scale[group])).float()
    ng=len(pose_groups(s['q']))
    # The removed free mounting-rotation block is never reintroduced as a source.
    mask=packed['mask'].double()
    coverage=(mask[:3].mean()+mask[3:9].mean()+mask[9:].mean())*.75/4
    loads=(q['kg_mask'].double().reshape(len(q['q']),-1).mean(1) + q['com_mask'].double().reshape(len(q['q']),-1).mean(1))*.25/2
    share=((1-coverage-loads)*max(0.,min(1.,(ng-2)/12))).to(nominal)[:,None]
    return torch.lerp(nominal,estimated,share).double()

@torch.inference_mode()
def total(net,packed):
    """Old direct expert; the supplied parent net and the source labels are never read."""
    return apply(packed,True)

@torch.inference_mode()
def clean_total(net,packed):
    """Same public equations; original published initialization, no legacy learned shrinkage."""
    return apply(packed,False)


@torch.inference_mode()
def internal_total(net,packed):
    """Untrained geometric prior with the three free first-connection angular columns removed."""
    return apply(packed,False,internal_only=True)
