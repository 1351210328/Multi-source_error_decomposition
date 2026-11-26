"""Fixed-total conditional source-marginal predictor for a declared world axis system."""
import torch
from frozen_load_gate import SceneModel as Incumbent
from marginal_features import support_summary,describe
from choice import IntervalHead,DIM

class SceneModel(Incumbent):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.interval_head=IntervalHead()
        self.register_buffer('minimum_expected_gain',torch.tensor(.05))
        self.register_buffer('enabled_interval',torch.tensor(True))
    def condition(self,inputs):
        cache=super().condition(inputs)
        query=[{k:v for k,v in s.items() if k in ('command_joint_deg','load_group','target_pose','nominal_flange_pose')} for s in inputs['support']]
        p=super().forward(dict(inputs,query=query),support_cache=cache)['parts']
        cache['marginal_support']=support_summary(inputs,p)
        return cache
    def trial_inputs(self,inputs,cache=None,return_diagnostics=False):
        if cache is None:cache=self.condition(inputs)
        out=super().forward(inputs,return_diagnostics=return_diagnostics,support_cache=cache)
        v=describe(inputs,cache,cache['marginal_support'],out['parts'][:,:,:3])
        if v[0].shape[1]!=DIM:raise ValueError(('Incorrect public features',v[0].shape))
        return (out,*v)
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        out,x,base,hint,mask=self.trial_inputs(inputs,support_cache,return_diagnostics)
        if not self.enabled_interval:return out
        d=self.interval_head.decide(x,base,hint,mask,self.minimum_expected_gain)[:,:3]
        change=torch.cat((d,-d.sum(1,keepdim=True)),1)
        out['parts']=torch.cat((base+change,out['parts'][:,:,3:]),2)
        return out
