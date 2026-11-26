"""PSD kernel trained from simulator source covariance; all runtime inputs are public."""
import torch
from kernel_weights import TERMS

def empirical(a,b,qa,qb,ta,tb):
    d=torch.cdist(a,b).square()
    rot=(1.-(qa@qb.T).square()).clamp(0.,1.)
    same=ta[:,None]==tb[None,:]
    out=torch.zeros_like(d)
    for ell,ang,shared_load,w in TERMS:
        z=(d*(-.5/ell**2) if ell else 0.)+(rot*(-.5/ang**2) if ang else 0.)
        val=torch.exp(z) if isinstance(z,torch.Tensor) else 1.
        out=out+w*val*(same if shared_load else 1.)
    return .92*out

