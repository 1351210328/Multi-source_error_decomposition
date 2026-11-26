"""Parent + learned conserved allocation + optional independently evidenced nonlinear joint flexure."""
import torch
from torch import nn
from base_allocation import SceneModel as Allocation
from nonlinear_load import candidate


class SceneModel(Allocation):
    def __init__(self,*args,inverse_strength=0.,inverse_evidence=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.inverse_gain=nn.Parameter(torch.tensor(float(inverse_strength)))
        self.inverse_evidence=inverse_evidence

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        out=super().forward(inputs,return_diagnostics,support_cache)
        vec,quality=candidate(inputs,out["parts"])
        g=self.inverse_gain.clamp(0,2)
        if self.inverse_evidence:g=g*quality[0]
        step=g*vec
        zeros=torch.zeros_like(step)
        out["parts"]=out["parts"]+torch.stack((zeros,zeros,step,-step),1)
        if return_diagnostics:out["diagnostics"].update(nonlinear_load_gain=float(g.detach()),nonlinear_load_heldout_quality=quality.detach().tolist())
        return out
