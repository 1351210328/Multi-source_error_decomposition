"""Privileged simulation-target regression with public mechanically observable directions protected."""
import torch
from torch import nn
import posterior
from inverse_mechanics import jacobian,make_rows

def features(public,state):
 info,z=state;initial=info['theta'];u=make_rows(public,public['support'],z,info['names']);r=u['reach'];rt=u['rating']
 coeff=z.new_tensor(posterior.PRIOR['coefficients'])
 reg=z.new_tensor([1.,torch.log(z.new_tensor(r/1000)).item(),torch.log(z.new_tensor(rt)).item()])
 scales=(reg@coeff).exp();ds=scales[z.new_tensor(posterior.PRIOR['index']).long()]
 srcmask=~info['known'][3:18];m=len(info['names']);rows=public['support'];a=[i for i,x in enumerate(rows) if x['actual_orientation_wxyz']['observed_mask']]
 J=jacobian(u,info,z)[:,:,3:18]*ds[None,None,3:18];J=J*srcmask[None,None,:]
 h=J[:,:3].reshape(-1,15)/scales[4].clamp_min(.05);G=h.T@h
 if a:
  h=J[a,3:].reshape(-1,15)/.015;G+=h.T@h
 # Q downweights directions already well constrained by public observations.
 E,V=torch.linalg.eigh(G)
 Q=(V*(1+E.clamp_min(0)/128.).rsqrt()[None,:])@V.T
 Q=srcmask[:,None]*Q*srcmask[None,:]
 obs=z.new_tensor([x['total_position_error_mm'] for x in rows]);radius=obs.square().mean().sqrt()/scales[4]
 shape=reg[1:];extras=z.new_tensor([len(rows)/128.,len(a)/max(len(rows),1),len(set(x['load_group'] for x in rows))/max(m,1),radius.item()])
 f=torch.cat((shape,extras,initial[:18]/ds,z[:18]/ds,(z-initial)[:18]/ds,info['known'][:18].double(),
       Q.diagonal(),E.log1p().clamp(0,30)/10,
       z.new_tensor([z[18:].mean().item(),z[18:].std(unbiased=False).item(),info['known'][18:].double().mean().item()])))
 return f.clamp(-15,15).float(),Q.float(),srcmask.float(),ds[3:18]

class ParameterHead(nn.Module):
 def __init__(self,width=111):
  super().__init__();self.seq=nn.Sequential(nn.Linear(width,72),nn.SiLU(),nn.Linear(72,48),nn.SiLU(),nn.Linear(48,15))
  nn.init.zeros_(self.seq[-1].weight);nn.init.zeros_(self.seq[-1].bias)
 def forward(self,f,Q):return (Q@self.seq(f).unsqueeze(-1)).squeeze(-1)

def adjusted(public,state,net):
 f,Q,mask,sc=features(public,state)
 info,z=state
 new=z.clone();device=next(net.parameters()).device;dy=net(f.to(device),Q.to(device)).to(z)
 new[3:18]=z[3:18]+dy*sc
 new[12:18]=new[12:18].clamp_min(0.)
 return info,new
