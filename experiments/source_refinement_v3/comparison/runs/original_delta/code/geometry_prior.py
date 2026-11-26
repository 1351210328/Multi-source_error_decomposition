"""Support-only empirical Bayes shrinkage of physically distinct geometry feature blocks."""
import math
import torch
from torch import nn


class GeometryPrior(nn.Module):
    # D already carries the released physical conversions; multipliers are dimensionless.
    def __init__(self):
        super().__init__()
        self.log_prior_dof=nn.Parameter(torch.tensor(math.log(4.)))
        self.exchange_logit=nn.Parameter(torch.tensor(0.7))
        self.log_block_offset=nn.Parameter(torch.zeros(4))

    @staticmethod
    def labels(design):
        n=design.shape[-1]
        if n!=135:
            # The public sparse-geometry fallback has no registered serial joint columns.
            return None
        groups=torch.zeros(n,dtype=torch.long,device=design.device)
        for j in range(6):
            groups[6+6*j:9+6*j]=1
        groups[42:126]=2
        groups[126:]=3
        return groups

    def support_evidence(self,design,state,ridge):
        """Effective identified dimensions and posterior coefficient energy under prior zero."""
        groups=self.labels(design)
        if groups is None or len(state["support_weights"])<3:
            return None
        n=len(state["support_weights"])
        x=design[:n].flatten(0,1)
        x=x*state["support_weights"].repeat_interleave(3).sqrt()[:,None]
        d=x.shape[1]
        if x.shape[0]<=d:
            cov=x@x.T+ridge*torch.eye(len(x),device=x.device,dtype=x.dtype)
            effective=(x*torch.linalg.solve(cov,x)).sum(0)
        else:
            cov=x.T@x+ridge*torch.eye(d,device=x.device,dtype=x.dtype)
            prior_fraction=ridge*torch.linalg.inv(cov).diagonal()
            effective=1.-prior_fraction
        effective=effective.clamp(0,1)
        gamma=torch.stack([effective[groups==g].sum() for g in range(4)])
        sumsq=torch.stack([state["beta"][groups==g].square().sum() for g in range(4)])
        noise=state["scale_mm"].clamp_min(.005)
        energy=sumsq*ridge/noise.square()
        return gamma,energy

    def scales(self,design,state,ridge):
        evidence=self.support_evidence(design,state,ridge)
        if evidence is None:
            return None,None
        gamma,energy=evidence
        nu=self.log_prior_dof.double().clamp(-1,5).exp()
        log_ratio=torch.log((energy+nu)/(gamma+nu))
        # The prior contributes a calibrated pseudo-count. Bounds keep extrapolated
        # coefficient scales within four times the nominal physical standard deviations.
        exchange=self.exchange_logit.double().sigmoid()
        offset=.5*torch.tanh(self.log_block_offset.double())
        multiplier=torch.exp((.5*exchange*log_ratio+offset).clamp(-math.log(4.),math.log(4.)))
        return multiplier,(gamma,energy)

    def run(self,head,inputs,cache=None):
        design=head.design(inputs)
        groups=self.labels(design)
        if cache is None:
            original=head.fit_design(inputs,design)
            scales,evidence=self.scales(design,original,head.log_ridge.double().clamp(-12,4).exp())
            altered=head.fit_design(inputs,design*scales[groups]) if scales is not None else original
        else:
            original,altered,scales,evidence=cache
        base=(design@original["beta"]).to(head.log_ridge.dtype)
        alternative=(design@(altered["beta"]*scales[groups])).to(base) if scales is not None else base
        return base,alternative,(original,altered,scales,evidence)

