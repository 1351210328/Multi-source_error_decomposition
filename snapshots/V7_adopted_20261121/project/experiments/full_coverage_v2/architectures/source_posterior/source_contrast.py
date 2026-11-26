"""Identifiable contrast updates for four prior covariance components."""
import math
from collections import defaultdict
import torch
from torch import nn
from support_layout import pose_groups


def _known_mass(row):
    v,m=row.get("value"),row.get("observed_mask")
    if isinstance(v,list) and len(v)==1:v=v[0]
    if isinstance(m,list) and len(m)==1:m=m[0]
    return float(v) if m==1 and isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) else None


def support_strength(support,loads):
    orientations=[bool(r["actual_orientation_wxyz"].get("observed_mask",0) and r["target_pose"].get("orientation_available",True)) for r in support]
    masses=[_known_mass(loads[r["load_group"]]["mass_kg"]) for r in support]
    varied=len({m for m in masses if m is not None})>=2
    if not any(orientations) and not varied:
        return 0.,0
    groups=pose_groups(support)
    informative=0
    for ids in groups:
        observed=any(orientations[i] for i in ids)
        # Near-neighbor folds cannot establish equal commanded configurations.
        exact=defaultdict(set)
        for i in ids:
            if masses[i] is not None:
                r=support[i]
                key=(tuple(r["command_joint_deg"]),tuple(r["target_pose"]["position_mm"]))
                exact[key].add(masses[i])
        if observed or any(len(values)>=2 for values in exact.values()):
            informative+=1
    return (min(1.,(informative-2)/6.) if informative>=4 else 0.),informative


class SourceContrast(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_damping=nn.Parameter(torch.tensor(math.log(.045)))
        self.step_logit=nn.Parameter(torch.tensor(0.))

    @staticmethod
    @torch.no_grad()
    def evidence(hs,remainder,noise,error):
        # Freeze the support evidence, not the updated posterior. This avoids
        # differentiating dense whitened Fisher estimates through every query chunk.
        columns=hs.detach().double()
        unknown=remainder.detach().double()
        covariance=columns@columns.T+(unknown+unknown.T)/2+torch.diag(noise.detach().double())
        L,info=torch.linalg.cholesky_ex(covariance)
        if int(info.item())!=0:
            return None
        q=torch.linalg.solve_triangular(L,columns,upper=False)
        phi=[f@f.T for f in q.split(6,dim=1)]
        u=torch.linalg.solve_triangular(L,unknown,upper=False)
        last=torch.linalg.solve_triangular(L,u.T,upper=False).T
        phi.append((last+last.T)/2)
        phi=torch.stack(phi)
        y=torch.linalg.solve_triangular(L,error.detach().double()[:,None],upper=False).squeeze(1)
        tr=phi.diagonal(dim1=-2,dim2=-1).sum(-1).clamp_min(0)
        valid=tr>1e-7
        if int(valid.sum())<2 or not bool(valid[:3].any()):
            return None
        sqrt=tr.clamp_min(1e-7).sqrt()
        weights=sqrt*valid
        norm=phi*(valid/sqrt)[:,None,None]
        projector=torch.diag(valid.double())-torch.outer(weights,weights)/weights.square().sum()
        flat=norm.flatten(1)
        fisher=.5*(flat@flat.T)
        score=.5*((norm@y*y).sum(-1)-norm.diagonal(dim1=-2,dim2=-1).sum(-1))
        info=projector@fisher@projector
        return (info+info.T)/2,projector@score,tr,valid

    def forward(self,hs,remainder,noise,error,strength,diagnostics=False):
        fallback=hs.new_ones(4)
        if strength<=0:
            return fallback,{"reason":"no_independent_support_contrast"}
        record=self.evidence(hs,remainder,noise,error)
        if record is None:
            return fallback,{"reason":"no_estimable_physical_covariance_contrast"}
        info,g,tr,valid=record
        damping=self.log_damping.double().clamp(math.log(.004),math.log(.5)).exp()
        eye=torch.eye(4,device=info.device,dtype=info.dtype)
        h=info+damping*eye
        tilt=torch.linalg.solve(h,info@torch.linalg.solve(h,g))
        log_ratio=tilt/tr.clamp_min(1e-7).sqrt()*valid
        # Smooth trust radius preserves equality of proportional patterns.
        log_ratio=strength*self.step_logit.double().sigmoid()*log_ratio/(1+log_ratio.abs().amax()/math.log(4))
        # Preserve exactly the total whitened signal variance, for each support.
        scales=log_ratio.exp()
        scales=scales*tr.sum()/(tr*scales).sum()
        scales=torch.where(valid,scales,torch.ones_like(scales)).to(hs)
        note={"reason":"support_conditioned"}
        if diagnostics:
            spectrum=torch.linalg.eigvalsh(info)
            note.update(whitened_trace=tr.tolist(),fisher_contrast_spectrum=spectrum.tolist(),
                        rank_at_damping=int((spectrum>damping.detach()).sum()),scales=scales.detach().tolist(),
                        effective_rank=float((spectrum.clamp_min(0)/(spectrum.clamp_min(0)+damping.detach())).sum()))
        return scales,note

