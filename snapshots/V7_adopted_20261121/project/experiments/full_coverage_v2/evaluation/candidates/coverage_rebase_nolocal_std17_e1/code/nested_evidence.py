"""Nested geometric innovations accepted by paired out-of-pose empirical risk evidence."""
import torch
from torch import nn


LEVELS=(.25,.5,.75,1.)


def simplex_with_reserve(v):
    """Euclidean projection to pi>=0, sum(pi)<=1; reserve goes to the original expert."""
    pos=v.clamp_min(0.)
    if float(pos.detach().sum())<=1.:
        return pos
    z=torch.sort(v,descending=True).values
    k=torch.arange(1,len(z)+1,device=z.device,dtype=z.dtype)
    thresholds=(z.cumsum(0)-1.)/k
    threshold=thresholds[z>thresholds][-1]
    return (v-threshold).clamp_min(0.)


class NestedEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.penalty_logit=nn.Parameter(torch.tensor(-.35))
        self.log_diversification=nn.Parameter(torch.tensor(-3.5))

    def forward(self,gains,movements):
        n=len(gains)
        if n<5:
            return gains.new_zeros(2),{"informative_pose_count":n,"admitted":0}
        mean=gains.mean(0)
        se=gains.std(0,unbiased=True)/(n**.5)
        loo=(n*mean[None]-gains)/(n-1)
        # A positive supported lower margin and every remove-one-group margin are required.
        k=.5+torch.nn.functional.softplus(self.penalty_logit)
        score=torch.minimum(mean-k*se,loo.amin(0))
        # Stronger changes pay a larger diversification cost through a common,
        # scale-equivariant normalization. Projection leaves unsupported mass at zero.
        temperature=self.log_diversification.clamp(-7.,0.).exp()*movements.detach().mean().clamp_min(1e-5)
        pi=simplex_with_reserve(score.flatten()/temperature.clamp_min(1e-8)).reshape_as(score)
        levels=pi.new_tensor(LEVELS)
        amount=pi@levels
        return amount,{"informative_pose_count":n,"admitted":int((score.detach()>0).sum()),
                       "gain_lower_mm":score.detach().tolist(),"geometry_weights":amount.detach().tolist()}

