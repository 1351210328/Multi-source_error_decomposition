"""Frozen support-only nominal-reference candidate with exact fallback and additive closure."""
import torch
from total_preserve_20261121.consistency import deviations
from total_preserve_20261121.reference_transfer import candidates
from rebuild_v7_20261121.training.model import predict as original

def apply(net, public, base=None):
    """Return (full prediction, queried correction), using only declared public inputs."""
    with torch.inference_mode():
        base=original(net,public) if base is None else base
        support_discrepancy,_=deviations(public['support'],public['query'],public['reach'])
        if not support_discrepancy.any():
            return base,torch.zeros_like(base['total'][:,:3])
        d=candidates(net,public,base)['cv_xyz']
        if not torch.any(d):
            return base,d
        fixed=dict(base)
        fixed['total']=base['total'].clone()
        fixed['parts']=base['parts'].clone()
        fixed['total'][:,:3]+=d
        fixed['parts'][:,3,:3]+=d
        if not torch.equal(fixed['parts'][:,:3],base['parts'][:,:3]) or not torch.equal(fixed['parts'][:,:,3:],base['parts'][:,:,3:]):
            raise ArithmeticError('Frozen sources or attitude changed')
        if (fixed['parts'].sum(1)-fixed['total']).abs().max()>1e-7:raise ArithmeticError('Closure error')
        return fixed,d

