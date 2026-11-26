"""Hard-reward physical action policy on public support/nominal query features."""
import torch
from direction_parent import SceneModel as Base
from public_policy import correction

class SceneModel(Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        t=torch.zeros((3,64,3),dtype=torch.int16);t[:,:,0]=-1
        self.register_buffer('action_tree',t)
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        o,dx,g=self.components(inputs,support_cache,return_diagnostics)
        p=o['parts'];step=torch.as_tensor(correction(dx,g,self.action_tree.cpu().numpy()),device=p.device)
        d=torch.cat((step,-step.sum(1,keepdim=True)),1)
        o['parts']=torch.cat((p[:,:,:3]+d,p[:,:,3:]),dim=2)
        return o

