"""Frozen total with constrained pair choices selected by expected number of accepted source coordinates."""
import torch
from distribution_parent import SceneModel as Parent
from pair_actions import PairHead

class SceneModel(Parent):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.pair_head=PairHead()
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        o,x,base,hint,mask=self.trial_inputs(inputs,support_cache,return_diagnostics)
        if not self.enabled_interval:return o
        d=self.pair_head.choose(x,base,hint,mask,self.minimum_expected_gain)[:,:3]
        d=torch.cat((d,-d.sum(1,keepdim=True)),1)
        o['parts']=torch.cat((base+d,o['parts'][:,:,3:]),2)
        return o
