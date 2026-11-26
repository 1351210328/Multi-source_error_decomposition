"""Shared conservative source calibration for world-frame industrial robot error estimation."""
import math
import torch
from torch import nn
from legacy_world_model import SceneModel as Legacy
from nonlinear_load import candidate as inverse_candidate

N_PER_SOURCE=8
N_FEATURES=3*N_PER_SOURCE

def reference_components(net,inputs,support_cache=None,return_diagnostics=False):
    if inputs["scene"]["coordinate_system"]["output_frame"] not in ("scene","world","world_frame"):
        raise ValueError("This estimator is defined only in world coordinates")
    out=net.base_prediction(inputs,return_diagnostics=return_diagnostics,support_cache=support_cache)
    base=out["parts"]
    feat,movable,vec=net.encode_refinement(inputs,base)
    learned=net.allocation.apply_cached(base,feat,movable,vec)-base
    projection,quality=inverse_candidate(inputs,base)
    gain=net.inverse_gain.clamp(0.,2.)
    if net.inverse_evidence:gain=gain*quality[0]
    inv=gain*projection
    zero=torch.zeros_like(inv)
    legacy=(base+learned)+torch.stack([zero,zero,inv,-inv],dim=1)
    # Coefficients are scalar per physical vector, with distinct position/rotation fits.
    # The final two columns separately retain the old learned or gravity-based correction.
    # Known sources are protected for the non-legacy vectors. Zero mass stays force-free.
    columns=[]
    for j in range(3):
        v=[movable[:,j,None]*base[:,k] for k in range(4)]
        v.extend((movable[:,j,None]*vec,movable[:,j,None]*base[:,3]*(math.log2(max(len(inputs["support"]),1)/32.)/3),
                  learned[:,j],inv if j==2 else zero))
        columns.append(torch.stack(v,dim=-1))
    return out,legacy,torch.stack(columns,dim=1)

class SceneModel(Legacy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer("source_coefficients",torch.zeros((2,3,N_PER_SOURCE)))

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        out,_,x=reference_components(self,inputs,support_cache,return_diagnostics)
        k=self.source_coefficients.repeat_interleave(3,0).permute(1,0,2)
        step=(x*k[None]).sum(-1)
        change=torch.cat((step,-step.sum(1,keepdim=True)),1)
        out["parts"]=out["parts"]+change
        return out
