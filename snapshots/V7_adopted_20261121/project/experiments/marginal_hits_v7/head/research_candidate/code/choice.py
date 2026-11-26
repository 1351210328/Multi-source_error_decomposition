"""Posterior probability of a fixed-width interval, followed by an additive constrained Bayes decision."""
import math
import torch
from torch import nn
import torch.nn.functional as F
TOL=.158004
DIM=169
K=5

class IntervalHead(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(DIM,112),nn.LayerNorm(112),nn.SiLU(),
            nn.Linear(112,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,4*3*(2+K*2)))
    def parameters_for(self,x,base,hint):
        p=self.net(x).reshape(-1,4,3,2+K*2);shape=p[:,:,:,:2]
        magnitude=(.3+base.abs()+.4*base.abs().mean(1,keepdim=True)+.3*hint.abs()).clamp(.3,20.)
        learned=magnitude[:,:,:,None]*2.*torch.tanh(shape)
        mu=torch.cat((torch.zeros_like(learned[:,:,:,:1]),-base[:,:,:,None],hint[:,:,:,None],learned),-1)
        sd=.012+F.softplus(p[:,:,:,2:2+K])*(.25+.4*magnitude[:,:,:,None])
        logpi=torch.log_softmax(p[:,:,:,2+K:],dim=-1)
        return mu,sd,logpi
    @staticmethod
    def probability(queries,mu,sd,lp):
        # queries [N,S,D,A]; integrated marginal probability [N,S,D,A].
        z=(queries[...,None]-mu[:,:,:,None,:])/sd[:,:,:,None,:]
        half=TOL/sd[:,:,:,None,:]
        return ((torch.sigmoid(z+half)-torch.sigmoid(z-half))*lp.exp()[:,:,:,None,:]).sum(-1)
    def train_loss(self,x,base,hint,m,y,criterion):
        mu,sd,lp=self.parameters_for(x,base,hint);active=m.float();den=active.sum().clamp_min(1.)
        target=y[...,None];z=(target-mu)/sd
        nll=-torch.logsumexp(lp-sd.log()-F.softplus(-z)-F.softplus(z),-1)
        # Binary outcomes at candidate intervals are observed exactly in simulation, irrespective of source independence.
        probes=torch.cat((mu.detach(),.5*mu.detach(),(lp.exp()*mu).sum(-1,keepdim=True).detach()),-1)
        ih=(target-probes).abs()<=TOL
        pred=self.probability(probes,mu,sd,lp).clamp(1e-5,1-1e-5)
        bce=F.binary_cross_entropy(pred,ih.to(pred),reduction='none').mean(-1)
        near=torch.log1p(((target-mu)/TOL).square()).min(-1).values
        return ((criterion*nll+bce+.07*near)*active).sum()/den
    @torch.no_grad()
    def decide(self,x,base,hint,m,min_gain):
        mu,sd,lp=self.parameters_for(x,base,hint)
        options=torch.cat((mu,.5*mu,(lp.exp()*mu).sum(-1,keepdim=True)),-1)
        expected=self.probability(options,mu,sd,lp)
        mode=options.gather(-1,expected.argmax(-1,keepdim=True)).squeeze(-1)*m
        zero=torch.zeros_like(mode)
        acts=[zero];valid=[torch.ones_like(m[:,3])]
        for anchor in range(4):
            for fac in (.5,1.):
                act=mode.clone()*fac;act[:,anchor]=0.;act[:,anchor]=-act.sum(1)
                acts.append(act);valid.append(m[:,anchor])
            for s in range(4):
                if s!=anchor:
                    act=zero.clone();act[:,s]=mode[:,s];act[:,anchor]=-mode[:,s]
                    acts.append(act);valid.append(m[:,anchor]&m[:,s])
        acts.append(mode-m*mode.sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1));valid.append(valid[0])
        bank=torch.stack(acts,dim=-1);ok=torch.stack(valid,-1)
        score=self.probability(bank,mu,sd,lp).sum(1).masked_fill(~ok,-1e5)
        best,idx=score.max(-1);idx=torch.where(best-score[...,0]>=min_gain,idx,torch.zeros_like(idx))
        return bank.gather(-1,idx[:,None,:,None].expand(-1,4,-1,1)).squeeze(-1)
