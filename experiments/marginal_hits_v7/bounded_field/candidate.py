"""Frozen total prediction, public-field empirical Bayes source decomposition."""
import torch
from v6_parent_release import SceneModel as Frozen
import source_posterior
import bounded_latents

class SceneModel(Frozen):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('bounded_field_gain',torch.ones(3,dtype=torch.float64))

    def condition(self,inputs):
        cache=super().condition(inputs)
        state=None
        if source_posterior.active(inputs):
            first=inputs['support'][0]
            query={k:first[k] for k in ('command_joint_deg','target_pose','nominal_flange_pose','load_group') if k in first}
            completed=super().forward(dict(inputs,query=[query]),support_cache=cache)['completion']
            initial=source_posterior.fit(inputs,completed)
            state=bounded_latents.update(inputs,initial)
        return dict(parent=cache,physical_state=state)

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        c=self.condition(inputs) if support_cache is None else support_cache
        out=super().forward(inputs,return_diagnostics=return_diagnostics,support_cache=c['parent'])
        state=c['physical_state']
        if state is None:return out
        parts=out['parts'];base=parts[:,:3,:3].double()
        known=source_posterior.known_positions(inputs,state).to(base)
        delta=(known-base)*self.bounded_field_gain.to(base)[:,None]
        shifts=torch.cat((delta,-delta.sum(1,keepdim=True)),1)
        out['parts']=torch.cat(((parts[:,:,:3].double()+shifts).to(parts),parts[:,:,3:]),dim=2)
        return out

