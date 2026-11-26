"""Group-cross-fitted direct total expert with optional command reference anchoring."""
import torch
from direct_geometry import RobustConnectionPrior
from ensemble import SceneModel as Ensemble, pose_groups, as_query
from reference import nominal_reference


class ReferenceExpert(RobustConnectionPrior):
    def __init__(self, mode='adaptive'):
        super().__init__()
        if mode not in ('off','unit','adaptive'):
            raise ValueError('Reference mode must be off, unit or adaptive')
        self.mode=mode

    def endpoints(self,inputs,g):
        zero=super().forward(inputs)['residual_mm']
        one=super().forward(inputs,support_mean_mm=g)['residual_mm']+g.to(zero)
        return zero,one

    @torch.no_grad()
    def support_slope(self,inputs):
        records=inputs['support']
        groups=pose_groups(records)
        if len(groups)<3:
            return self.log_ridge.new_zeros(()),{}
        scores=[];differences=[]
        for f in range(3):
            selected=groups[f::3]
            held=[i for group in selected for i in group]
            used=set(held)
            split=dict(inputs,support=[r for i,r in enumerate(records) if i not in used],query=[as_query(records[i]) for i in held])
            g=nominal_reference(split,self.log_ridge.double())
            zero,unit=self.endpoints(split,g)
            ns=len(split['support'])
            y=g.new_tensor([records[i]['total_position_error_mm'] for i in held])
            error=y-zero[ns:].double()
            d=unit[ns:].double()-zero[ns:].double()
            offset=0
            for group in selected:
                end=offset+len(group)
                dg=d[offset:end];err=error[offset:end]
                scores.append(torch.stack(((dg*err).sum(1).mean(),dg.square().sum(1).mean())))
                differences.append(dg.abs().mean())
                offset=end
        scores=torch.stack(scores)
        contrast=torch.stack(differences).mean()
        info=scores[:,1].sum()
        # A scatter much smaller than the experimental coordinate resolution provides
        # no usable evidence for differentiating two nearly identical predictors.
        floor=.001
        ident=contrast.item()>floor
        slope=(scores[:,0].sum()/info.clamp_min(1e-14)).clamp(0,1) if ident else info.new_zeros(())
        return slope,{'oof_contrast_mae_mm':contrast.item(),'reference_distinguishable':ident,'pose_groups':len(groups)}

    def forward(self,inputs,support_mean_mm=None):
        if support_mean_mm is not None:
            raise ValueError('ReferenceExpert is an independent total predictor')
        g=nominal_reference(inputs,self.log_ridge.double())
        n=len(inputs['support'])
        if self.mode=='off' or g is None or not n:
            result=super().forward(inputs)
            result.update(reference_weight=0.,reference_available=g is not None)
            return result
        support_amplitude=g[:n].square().sum(-1).mean().sqrt().item()
        if self.mode=='adaptive' and support_amplitude<=.001:
            result=super().forward(inputs)
            result.update(reference_weight=0.,reference_available=True,support_reference_rms_mm=support_amplitude,
                          reference_distinguishable=False)
            return result
        g0,g1=self.endpoints(inputs,g)
        if self.mode=='unit':
            slope=g1.new_ones(())
            extra={}
        else:
            slope,extra=self.support_slope(inputs)
        return {'residual_mm':g0+(g1-g0)*slope.to(g0),'reference_weight':slope.item(),
                'reference_available':True,'support_reference_rms_mm':support_amplitude,**extra}


class SceneModel(Ensemble):
    def __init__(self,width=48,nonlinear=True,tangent=True,robust=True,evidence=True,reference_mode='adaptive'):
        super().__init__(width=width,nonlinear=nonlinear,tangent=tangent,robust=robust,evidence=evidence)
        self.direct=ReferenceExpert(reference_mode)

