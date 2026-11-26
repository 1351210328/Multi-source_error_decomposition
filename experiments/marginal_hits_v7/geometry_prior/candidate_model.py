"""Zero-sum source transfer using a training-learned mechanical posterior. The total tensor stays frozen."""
import torch
from geometry_base_v6 import SceneModel as Frozen
import posterior

class SceneModel(Frozen):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('geometry_posterior_gain_radius',torch.zeros(4,3,2,dtype=torch.float64))
    def condition(self,inputs):
        frozen=super().condition(inputs)
        state=None
        band=posterior.group_key(inputs)
        if posterior.active(inputs) and self.geometry_posterior_gain_radius[band,:,0].ne(0).any():
            # Only public support records are available at conditioning time.
            s=inputs['support'][0]
            q={k:s[k] for k in ('target_pose','command_joint_deg','load_group','nominal_flange_pose') if k in s}
            b=super().forward(dict(inputs,query=[q]),support_cache=frozen)
            state=posterior.fit(inputs,b['completion'])
        return dict(v6_source_cache=frozen,geometry_state=state,geometry_band=band)
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        c=self.condition(inputs) if support_cache is None else support_cache
        out=super().forward(inputs,return_diagnostics=return_diagnostics,support_cache=c['v6_source_cache'])
        state=c['geometry_state']
        if state is None:return out
        parts=out['parts'];base=parts[:,:3,:3].double()
        trial=posterior.known_positions(inputs,state).to(base)
        coef=self.geometry_posterior_gain_radius[c['geometry_band']].to(base)
        delta=trial-base
        norm=torch.linalg.norm(delta,dim=2,keepdim=True).clamp_min(1e-10)
        correction=coef[:,0,None]*delta*(coef[:,1,None]/norm).clamp(max=1.)
        steps=torch.cat([correction,-correction.sum(1,keepdim=True)],1)
        out['parts']=torch.cat(((parts[:,:,:3].double()+steps).to(parts),parts[:,:,3:]),dim=2)
        return out
