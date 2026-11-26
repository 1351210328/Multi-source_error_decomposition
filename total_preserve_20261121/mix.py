"""Support-only cross-prediction for a locally calibrated total-field correction."""
import numpy as np
import torch
from .physical.advanced import design,estimate
from .physical.candidate import applicable
from .experts.estimator import predict as geometry_gp
from .consistency import deviations
from rebuild_v7_20261121.training.link_residual import subset,pose_groups
from rebuild_v7_20261121.training.model import predict

NAMES=('base','rigid','elastic','distributed','gp','reference','distributed_reference','axis_rigid','axis_student','axis_harm')
def eligible(p):
    # Retain the structured full-parameter model for directly observed scene parameters.
    return not bool(p['mask'].any() or p['angle_mask'].any()) and applicable(p['support'])
def experts(net,p,base=None):
    if base is None:base=predict(net,p,refine=False)
    s=p['support'];q=p['query'];y=p['observed'][:,:3].numpy()
    a,z=(design(row,p['reach'],p['rating']) for row in (s,q))
    ds,dq=deviations(s,q,p['reach'])
    b=base['total'][:,:3].numpy()
    guesses=[b,estimate(a[0],y,z[0],.00005,.5),estimate(a[2],y,z[2],.003,.65),estimate(a[1],y,z[1],.0003,.55),geometry_gp(p).numpy()]
    # Prior coefficient −1 for a difference between two nominal representations.
    # The field fit on the supports removes the part already explained by the other geometric coordinates.
    for i,r,c in ((0,.00005,.5),(1,.0003,.55)):
        guesses.append(estimate(a[i],y+ds,z[i],r,c)-dq)
    from .robust_custom import forecast as robust
    guesses.extend(robust(p))
    return np.stack(guesses)
def evidence(net,p,base):
    pred=experts(net,p,base)
    s=p['support'];y=p['observed'][:,:3].numpy()
    groups=pose_groups(s['q']);n=len(y)
    folds=min(5,len(groups))
    cv=np.empty((len(NAMES),n,3))
    for f in range(folds):
        ix=sum(groups[f::folds],[]);tr=np.ones(n,bool);tr[ix]=False
        fold=dict(p,support=subset(s,tr),query=subset(s,ix),observed=p['observed'][tr],angle_mask=p['angle_mask'][tr])
        if 'support_extra_variance_mm2' in p:fold['support_extra_variance_mm2']=p['support_extra_variance_mm2'][tr]
        cv[:,ix]=experts(net,fold)
    g=np.empty(n,int)
    for i,ix in enumerate(groups):g[ix]=i
    return pred,cv-y,g
def weights(cv,g,pred,scheme):
    losses=np.stack([np.abs(cv[:,g==i,:]).mean(1) for i in np.unique(g)],1)
    # Candidate weights are learned at this installation from different support poses.
    axis=losses.mean(1);global_mae=axis.mean(1,keepdims=True)
    name,axis_weight,power,base_prior,gp_prior=scheme
    risk=axis_weight*axis+(1-axis_weight)*global_mae
    prior=np.array([base_prior,1.,1.,1.,gp_prior,.6,.6,1.,1.,1.])[:,None]
    scale=1e-6+np.median(risk,axis=0,keepdims=True)
    score=np.log(prior)-power*np.log(.02+risk/scale)
    w=np.exp(score-score.max(0,keepdims=True));w/=w.sum(0,keepdims=True)
    metric=(w*axis).sum(0).mean()
    return w,metric
def correction(net,p,b,policy):
    if not eligible(p):return b,None
    pred,cv,g=evidence(net,p,b)
    w,risk=weights(cv,g,pred,policy['scheme'])
    limit=policy.get('limit',1.e6)
    per_group=[]
    local_err=np.abs((w[:,None,:]*cv).sum(0)).mean(1)
    base_err=np.abs(cv[0]).mean(1)
    for k in np.unique(g):per_group.append(float((base_err[g==k]-local_err[g==k]).mean()))
    gain=np.asarray(per_group)
    score=gain.mean()/(gain.std()/np.sqrt(len(gain))+.005)
    if risk>limit or score<policy.get('confidence',0):return b,None
    delta=np.sum(w[:,None,:]*(pred-pred[:1]),axis=0)
    source=b['parts'].clone();change=b['total'].new_tensor(delta)
    source[:,3,:3]+=change
    total=b['total'].clone();total[:,:3]=source[:,:,:3].sum(1)
    out=dict(b,total=total,parts=source)
    return out,{'support_cv_mae_mm':risk,'weights':w.tolist()}

