"""A train-supervised low-dimensional rotation/joint/compliance refinement and conserved source transfer."""
import torch
from gaussian_scene_model import SceneModel as Gaussian
from geometry_base_v6 import SceneModel as Frozen
import posterior,teacher

class SceneModel(Gaussian):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self.mechanical_teacher=teacher.ParameterHead(111)
  self.register_buffer('supervised_transfer',torch.zeros(4,3,dtype=torch.float64))
 def condition(self,inputs):
  c=super().condition(inputs);s=c['geometry_state'];c['teacher_state']=None
  if s is not None and self.supervised_transfer[c['geometry_band']].ne(0).any():
   c['teacher_state']=teacher.adjusted(inputs,s,self.mechanical_teacher)
  return c
 def forward(self,inputs,return_diagnostics=False,support_cache=None):
  c=support_cache if support_cache is not None else self.condition(inputs)
  o=Frozen.forward(self,inputs,return_diagnostics=return_diagnostics,support_cache=c['v6_source_cache'])
  state=c['geometry_state']
  if state is None:return o
  raw=o['parts'];base=raw[:,:3,:3].double();b=c['geometry_band'];coeff=self.geometry_posterior_gain_radius[b].to(base)
  def limited(s):
   d=posterior.known_positions(inputs,s).to(base)-base
   norm=torch.linalg.norm(d,dim=-1,keepdim=True).clamp_min(1e-10)
   return coeff[:,0,None]*d*(coeff[:,1,None]/norm).clamp(max=1.)
  shift=limited(state)
  if c['teacher_state'] is not None:
   alt=limited(c['teacher_state']);shift=shift+self.supervised_transfer[b,:,None].to(base)*(alt-shift)
  step=torch.cat([shift,-shift.sum(1,keepdim=True)],1)
  o['parts']=torch.cat([(raw[:,:,:3].double()+step).to(raw),raw[:,:,3:]],2)
  return o
