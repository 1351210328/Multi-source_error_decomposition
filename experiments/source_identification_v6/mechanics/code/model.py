"""World-frame mechanical source re-estimation with public measurements and locked original totals."""
import torch
from incumbent_v5 import SceneModel as Frozen
from inverse_mechanics import fit,predict

class SceneModel(Frozen):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('mechanical_gains',torch.zeros(4,3,2))
    def condition(self,inputs):
        cache=super().condition(inputs)
        sq=[{k:v for k,v in inputs['support'][0].items() if k in ('nominal_flange_pose','target_pose','command_joint_deg','load_group')}]
        with torch.no_grad():
            prior=self.base_prediction(dict(inputs,query=sq),support_cache=cache['parent'])
            cache['mechanical']=fit(inputs,prior['completion'],prior['total'].double())
        return cache
    def physical_trial(self,inputs,cache=None,return_diagnostics=False):
        if cache is None:cache=self.condition(inputs)
        original=super().forward(inputs,return_diagnostics=return_diagnostics,support_cache=cache)
        base=original['parts']
        refs=predict(inputs,cache['mechanical'],base.double())
        bank=(torch.stack(refs,dim=-1).to(base)-base[:,:3,:3,None]) if refs else base.new_zeros(len(base),3,3,2)
        band=(2 if cache['mechanical']['angular_support']>=4 else 0)+(1 if len(inputs['support'])>=64 else 0)
        return original,bank,band
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        original,bank,band=self.physical_trial(inputs,support_cache,return_diagnostics)
        corr=(bank*self.mechanical_gains[band,:,None,:]).sum(-1)
        source_step=torch.cat((corr,-corr.sum(1,keepdim=True)),1)
        base=original['parts'];original['parts']=torch.cat((base[:,:,:3]+source_step,base[:,:,3:]),dim=2)
        return original
