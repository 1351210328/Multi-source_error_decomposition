"""Sum of conditional expected marginal hit gains on disjoint physical source pairs."""
from itertools import combinations
import torch
from torch import nn
from choice import DIM,TOL

class PairHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.pairs=list(combinations(range(4),2))
        self.net=nn.Sequential(nn.Linear(DIM,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,3*6*10))
        nn.init.zeros_(self.net[-1].bias);nn.init.normal_(self.net[-1].weight,std=.008)
    def candidates(self,base,hint,mask):
        # Corrections are +s and -s to a pair; with four sources at most two disjoint transfers can coexist.
        p=[i for i,j in self.pairs];q=[j for i,j in self.pairs]
        a,b=base[:,p],base[:,q];h,k=hint[:,p],hint[:,q]
        x=torch.stack((-a,-a*.5,-a*.25,h,h*.5,b,b*.5,b*.25,-k,-k*.5),-1)
        valid=(mask[:,p]&mask[:,q])[...,None]&(x.abs()>1e-5)
        return x,valid
    def expected(self,x):
        return self.net(x).reshape(-1,6,3,10)
    def train_loss(self,x,base,hint,mask,y):
        act,valid=self.candidates(base,hint,mask)
        p=[i for i,j in self.pairs];q=[j for i,j in self.pairs];a,b=y[:,p,...,None],y[:,q,...,None]
        wa=(act-a).abs()<=TOL;wb=(act+b).abs()<=TOL
        outcome=wa.float()+wb.float()-(a.abs()<=TOL).float()-(b.abs()<=TOL).float()
        sc=self.expected(x)
        return ((sc-outcome).square()*valid).sum()/valid.sum().clamp_min(1)
    @torch.no_grad()
    def choose(self,x,base,hint,mask,minimum):
        v,ok=self.candidates(base,hint,mask)
        u,idx=self.expected(x).masked_fill(~ok,-1e5).max(-1)
        steps=v.gather(-1,idx[...,None]).squeeze(-1)
        allow=(u>minimum);scores=u*allow;steps=steps*allow
        # Ordered pairs are (01,02,03,12,13,23). All three complete matchings include free zero actions.
        gain=torch.stack((scores[:,0]+scores[:,5],scores[:,1]+scores[:,4],scores[:,2]+scores[:,3]),-1)
        which=gain.argmax(-1)
        change=torch.zeros_like(base)
        for pair,(s,a) in enumerate(self.pairs):
            flag=(which==min(pair,5-pair))
            d=steps[:,pair]*flag
            change[:,s]+=d;change[:,a]-=d
        return change
