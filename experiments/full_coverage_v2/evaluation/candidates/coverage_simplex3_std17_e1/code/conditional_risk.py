"""Group-conditioned, shrinkage-regularized risk minimization on a two-dimensional simplex."""
import math
import torch
from torch import nn


def solve_triangle(h,b,cap,with_residual):
    """Exact batch QP under 0 <= eta <= beta <= cap; enumerate interior and three faces."""
    h00,h01,h11 = h[:,0,0],h[:,0,1],h[:,1,1]
    within = lambda x: torch.minimum(x.clamp_min(0),cap)
    edge_beta=within(b[:,0]/h00)
    zero=torch.zeros_like(cap)
    bottom=torch.stack((edge_beta,zero),-1)
    if not with_residual:
        return bottom
    diagonal=within(b.sum(1)/(h00+2*h01+h11))
    right=within((b[:,1]-h01*cap)/h11)
    free=torch.linalg.solve(h,b.unsqueeze(-1)).squeeze(-1)
    candidates=torch.stack((bottom,torch.stack((diagonal,diagonal),-1),
                            torch.stack((cap,right),-1),free),1)
    feasible=(free[:,1]>=0)&(free[:,0]>=free[:,1])&(free[:,0]<=cap)
    objective=(candidates*(candidates@h)).sum(-1)/2-(candidates*b[:,None]).sum(-1)
    scores=torch.cat((objective[:,:3],objective[:,3:].masked_fill(~feasible[:,None],torch.inf)),1)
    ids=scores.argmin(1)
    return candidates[torch.arange(len(h),device=h.device),ids]


class RiskFusion(nn.Module):
    def __init__(self,with_residual=True):
        super().__init__()
        self.with_residual=with_residual
        self.log_prior_strength=nn.Parameter(torch.tensor(0.0))
        self.prior_residual_logit=nn.Parameter(torch.tensor(-1.0))
        self.local_logit=nn.Parameter(torch.tensor(-1.0))

    def forward(self,proof,query_features,cap,temperature):
        # Contributions in proof have one row per held-out pose. Neither the
        # covariance nor the prior consumes any measurement on a prediction query.
        x,h,b,risk,energy=proof
        n=len(x)
        base=risk.mean(0)
        if self.with_residual:
            k=torch.exp(-.5*(query_features[:,None]-x[None,:]).square().sum(-1))
            local=self.local_logit.sigmoid()*n/(n+8.)
            weights=(1-local)/n+local*(k+1e-5)/(k+1e-5).sum(1,keepdim=True)
        else:
            weights=cap.new_full((len(cap),n),1./n)
        neff=weights.square().sum(1).reciprocal()
        # Whole groups receive a bounded leverage weight for squared loss. This
        # still retains signed XYZ covariance, including cancellation between experts.
        group_rmse=(energy.detach()+1e-9).sqrt()
        robust=(3*torch.quantile(group_rmse,.5).clamp_min(.01)/group_rmse).clamp(max=1)
        weights=weights*robust
        weights=weights/weights.sum(1,keepdim=True)
        neff=weights.square().sum(1).reciprocal()
        gram=torch.einsum('qg,gij->qij',weights,h)
        linear=weights@b
        risk_mean=weights@risk
        legacy=cap*torch.sigmoid(temperature*neff.sqrt()*torch.log((risk_mean[:,0]+.001)/(risk_mean[:,1]+.001)))
        prior=torch.stack((legacy,legacy*self.prior_residual_logit.sigmoid()),dim=1)
        # All entries have units mm². Ridge is relative to measured error and
        # scales as a finite prior sample size divided by effective pose count.
        rate=self.log_prior_strength.clamp(-3.,4.).exp()
        variance=(weights@energy).clamp_min(2.5e-5)
        ridge=rate*variance/neff+1e-7
        eye=torch.eye(2,device=gram.device,dtype=gram.dtype)
        gram=gram+ridge[:,None,None]*eye
        linear=linear+ridge[:,None]*prior
        return solve_triangle(gram.double(),linear.double(),cap.double(),self.with_residual).to(cap),neff,base

