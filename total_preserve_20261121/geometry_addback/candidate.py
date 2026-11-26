"""Add the direct total geometry branch to the frozen complete reconstructor."""
import numpy as np
import torch
from rebuild_v7_20261121.training import public_api
from rebuild_v7_20261121.training.model import predict
from . import direct,nominal

def gate(packed):
    # A 3-D affine world-reference error competes with the internal geometry explanation.
    # Require at least 16 distinct poses and at least 75% lower held-pose squared error
    # than this nuisance explanation. Both scores use commands alone.
    if bool(packed['mask'].any() or packed['angle_mask'].any()):return False
    if len(packed['support']['q'])<16:return False
    s=packed['support']
    ds,_=nominal.deviations(s,s,packed['reach'])
    if not np.any(ds) or len(direct.pose_groups(s['q']))<16:return False
    e=nominal.errors(s,packed['reach'])
    return bool(e is not None and e[2]+5e-6*packed['reach']<.5*min(e[0],e[1]))

@torch.inference_mode()
def use_direct(net,p):
    # Test on entire support poses left out of both fits. Every unique pose has one vote.
    if not gate(p):return False
    err=p['observed'].new_zeros(len(p['observed']))
    for ix,tr in direct.heldout_public(p,folds=4):
        y=p['observed'][ix,:3]
        base=predict(net,tr)['total'][:,:3]
        geom=direct.internal_total(net,tr)
        err[ix]=(base-y).abs().mean(1)-(geom-y).abs().mean(1)
    g=torch.stack([err[i].mean() for i in direct.pose_groups(p['support']['q'])])
    return bool(g.mean()>g.std(unbiased=True)/np.sqrt(len(g)))
@torch.inference_mode()
def forward(net,p):
    b=predict(net,p)
    if not use_direct(net,p):return b
    g=direct.internal_total(net,p);out=b['parts'].clone()
    # Allocate the newly explained residual only to the unknown position field.
    # The old measured branches still run and retain their individual results.
    out[:,3,:3]+=g-b['total'][:,:3]
    t=b['total'].clone();t[:,:3]=out[:,:,:3].sum(1)
    return dict(b,parts=out,total=t)
@torch.inference_mode()
def public_forward(net,public):
    return forward(net,public_api.adapt(public))

