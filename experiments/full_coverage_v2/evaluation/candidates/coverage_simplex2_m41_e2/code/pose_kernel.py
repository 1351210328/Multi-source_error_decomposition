"""Positive semidefinite residual covariance on position, orientation and payload groups."""
import torch
from torch import nn
from torch.nn.functional import normalize, softplus


class PosePayloadKernel(nn.Module):
    def __init__(self):
        super().__init__()
        # All lengths here are dimensionless. Translation is divided by nominal reach.
        self.log_position_width = nn.Parameter(torch.tensor([-.96,-.10]))
        self.log_rotation_width = nn.Parameter(torch.tensor([-.58,.28]))
        self.component_logits = nn.Parameter(torch.tensor([0.0,.1,.25,-.6,-1.3,-2.]))
        self.log_amplitude = nn.Parameter(torch.tensor(.15))

    def forward(self, p, quat, mass_ratio, load_tokens, loads, n, learned_gram):
        quat=normalize(quat,dim=1)
        dp=(p[:,None]-p[None,:n]).square().sum(-1)
        dot=quat@quat[:n].T
        # Frobenius separation of quaternion projectors divided by two.
        dr=(1-dot.square()).clamp_min(0)
        wp=softplus(self.log_position_width)+.025
        wr=softplus(self.log_rotation_width)+.025
        spatial=torch.exp(-.5*(dp[...,None]/wp.square()+dr[...,None]/wr.square()))
        centered=mass_ratio-.25
        mass_cov=centered[:,None]*centered[None,:n]
        hidden=p.new_tensor([1-float(loads[t]["mass_kg"]["observed_mask"]) for t in load_tokens])
        group=p.new_tensor([[float(i==j) for j in load_tokens[:n]] for i in load_tokens])
        group=group*hidden[:,None]*hidden[None,:n]
        weights=torch.softmax(self.component_logits,dim=0)
        pieces=torch.stack((learned_gram, spatial[...,0], spatial[...,1],torch.ones_like(dp),mass_cov,group),dim=-1)
        return (pieces@weights)*softplus(self.log_amplitude).square()
