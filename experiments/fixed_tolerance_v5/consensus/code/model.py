"""World-frame public inference with conditional interval-consensus source allocation."""
import torch
from public_features import SceneModel as PublicFeatures

# Each direction corrects one known source, with the opposite correction on the unknown source.
DIRECTIONS=((0,1),(1,1),(0,0),(1,0),(0,2),(1,2),(2,3),(2,5),(0,3),(1,3),(0,5),(1,5))

def groups(ctx):
    return ((ctx[:,0]>.15).long()+2*(ctx[:,1]>=.5).long()
            +4*(ctx[:,4:6].amin(1)>=.999).long()+8*(ctx[:,6]>=.999).long()
            +16*(ctx[:,7:10].amin(1)>=.999).long())

def redistribution(delta4,bank,ctx,weights):
    # Inputs have physical units. Mixing coefficients are dimensionless, shared across axes in each domain.
    w=weights[groups(ctx)].repeat_interleave(3,dim=1)
    delta=delta4*w[:,None,:,0]
    extra=torch.zeros_like(delta[:,:3])
    for d,(src,col) in enumerate(DIRECTIONS,1):
        extra[:,src]+=bank[:,src,:,col]*w[:,:,d]
    return delta+torch.cat((extra,-extra.sum(1,keepdim=True)),dim=1)

class SceneModel(PublicFeatures):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        w=torch.zeros(32,2,13);w[:,:,0]=1
        self.register_buffer("consensus_coefficients",w)
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        out,d4,bank,ctx=self.features(inputs,support_cache,return_diagnostics)
        out["parts"]=out["parts"]+redistribution(d4,bank,ctx,self.consensus_coefficients)
        return out

