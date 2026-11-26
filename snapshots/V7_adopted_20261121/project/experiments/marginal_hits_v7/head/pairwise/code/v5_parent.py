"""Unit-preserving source posterior and learned joint-tolerance correction for world coordinates."""
import math
import torch
from torch import nn
from frozen_v4 import SceneModel as V4,reference_components
from support_posterior import observed_fraction,solve_support,query_support

class AllocationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,2*3*6))
        nn.init.zeros_(self.linear[-1].weight);nn.init.zeros_(self.linear[-1].bias)
    def forward(self,signals,context):
        coeff=(2.*self.linear(context).reshape(-1,2,3,6).tanh()).repeat_interleave(3,dim=1).transpose(1,2)
        d=(coeff*signals).sum(-1)
        return torch.cat((d,-d.sum(1,keepdim=True)),1)

class SceneModel(V4):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fixed_head=AllocationHead()
        self.register_buffer('fixed_mode',torch.tensor(0))
    def condition(self,inputs):
        if inputs['scene']['coordinate_system']['output_frame'] not in ('scene','world','world_frame'):
            raise ValueError('Expected world coordinates')
        parent=super().condition(inputs)
        # Evaluate the three frozen known mechanisms at observed support commands, using copies of public commands only.
        support_query=[{k:v for k,v in r.items() if k in ('command_joint_deg','target_pose','load_group','nominal_flange_pose')} for r in inputs['support']]
        pub=dict(inputs,query=support_query)
        known=self.base_prediction(pub,support_cache=parent)['parts'][:,:3].sum(1).double()
        return {'parent':parent,'posterior':solve_support(inputs,known,known)}
    def features(self,inputs,support_cache=None,return_diagnostics=False):
        if support_cache is None:support_cache=self.condition(inputs)
        o,_,v4x=reference_components(self,inputs,support_cache['parent'],return_diagnostics)
        base=o['parts'];ref=base.double()
        v4k=self.source_coefficients.repeat_interleave(3,0).permute(1,0,2)
        v4d=(v4x*v4k[None]).sum(-1);v4=torch.cat((v4d,-v4d.sum(1,keepdim=True)),1)
        cache=support_cache['posterior']
        ri,rj,u,k=query_support(inputs,cache,ref)
        r=cache['reach'];scene=inputs['scene'];ns=len(inputs['support']);rows=inputs['query']
        names=('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')
        observed=[observed_fraction(scene[key]) for key in names];need=(1-min(observed[:2]),1-observed[2])
        groups=inputs['load_groups'];sc=[math.log2(ns/32)/3,cache['orientation_fraction'],math.log1p(cache['observed_rms'])/2,
            math.log(r/1000),*observed]
        g=[];en=[]
        rated=max(float(scene['robot_nominal'].get('rated_payload_kg',1.)),1e-6)
        for row in rows:
            m=groups[row['load_group']]['mass_kg'];km=observed_fraction(m);mc=observed_fraction(groups[row['load_group']]['com_flange_mm'])
            v=m['value'];v=v[0] if isinstance(v,list) else v;mass=float(v) if km else 0.
            g.append([*sc,km,mc,mass/rated])
            en.append([need[0],need[1],0. if km==1 and mass==0 else 1.-min(km,mc,observed[3])])
        en=base.new_tensor(en);u=u.to(base);ri=ri.to(base);rj=rj.to(base)
        x=[torch.stack((u-base[:,3],xj,base[:,3],base[:,j],v4[:,j],v4x[:,j,:,4]),-1) for j,xj in enumerate((ri,rj,torch.zeros_like(ri)))]
        bank=torch.stack(x,1)*en[:,:,None,None]
        # Each component's spatial magnitude and public kernel coverage gate the vector combination.
        ctx=torch.cat((base.new_tensor(g),k.to(base)[:,None],torch.log1p(base[:,:3,:3].norm(dim=-1))/2),dim=1)
        return o,v4,bank,ctx
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        o,v4,bank,ctx=self.features(inputs,support_cache,return_diagnostics)
        mode=int(self.fixed_mode)
        delta=self.fixed_head(bank,ctx) if mode==0 else v4 if mode==2 else torch.zeros_like(v4)
        o['parts']=o['parts']+delta
        return o
