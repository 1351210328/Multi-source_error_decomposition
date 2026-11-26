"""World-frame source allocator maximizing per-source fixed-tolerance success."""
import numpy as np
import torch
from frozen_v6 import SceneModel as V6
from marginal_features import D,G,features,cond

class SceneModel(V6):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('hit_weights',torch.zeros(3,G,D))
        self.register_buffer('hit_group_mode',torch.tensor(0))
    def condition(self,public):
        parent=super().condition(public)
        sq=[{k:v for k,v in s.items() if k in ('command_joint_deg','target_pose','load_group','nominal_flange_pose')} for s in public['support']]
        p=super().forward(dict(public,query=sq),support_cache=parent)['parts'][:,:,:3].detach().double().cpu().numpy()
        return {'v6':parent,'modal':cond(public,p)}
    def components(self,inputs,support_cache=None,return_diagnostics=False):
        if support_cache is None:support_cache=self.condition(inputs)
        o=super().forward(inputs,return_diagnostics,support_cache['v6'])
        dx,g=features(inputs,o['parts'][:,:,:3].detach().double().cpu().numpy(),support_cache['modal'])
        return o,dx,g
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        out,d,g=self.components(inputs,support_cache,return_diagnostics)
        parts=out['parts'];device=parts.device
        signals=torch.as_tensor(d,device=device);groups=torch.as_tensor(g[:,:,int(self.hit_group_mode)],dtype=torch.long,device=device)
        w=self.hit_weights[torch.arange(3,device=device)[None,:],groups]
        step=(signals*w[:,:,None,:]).sum(-1)
        delta=torch.cat([step,-step.sum(1,keepdim=True)],1)
        out['parts']=torch.cat([parts[:,:,:3]+delta,parts[:,:,3:]],-1)
        return out

