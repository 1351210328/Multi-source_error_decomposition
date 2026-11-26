"""Conservative finite-grid source allocation with a separately checked position hit constraint."""
import torch
from v5_parent import SceneModel as Parent

class SceneModel(Parent):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('position_gains',torch.ones((3,3)))
        self.register_buffer('install_anchor_v4',torch.tensor(False))
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        o,v4,bank,ctx=self.features(inputs,support_cache,return_diagnostics)
        step=self.fixed_head(bank,ctx)[:,:3].clone()
        n=len(inputs['support'])
        group=0 if n<=16 else 1 if n<=64 else 2
        step[:,:,:3]*=self.position_gains[group][None,:,None]
        if self.install_anchor_v4:step[:,0,:3]=v4[:,0,:3]
        o['parts']=o['parts']+torch.cat((step,-step.sum(1,keepdim=True)),1)
        return o
