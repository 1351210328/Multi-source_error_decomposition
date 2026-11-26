"""Group-cross-fitted physical and direct-total experts conditioned on measured support."""
import hashlib
import json
import math
import torch
from torch import nn
from physical_model import SceneModel as PhysicalModel
from direct_geometry import RobustConnectionPrior
from geometry import quat_rot


def pose_groups(records, tolerance_deg=.5):
    """Transitive periodic max-axis threshold, deterministic group/fold membership."""
    count=len(records)
    if not count:
        return []
    q=torch.tensor([r['command_joint_deg'] for r in records],dtype=torch.float64)
    neighbors=((q[:,None]-q[None,:]+180).remainder(360)-180).abs().amax(-1)<=tolerance_deg
    pending=set(range(count))
    groups=[]
    adj=neighbors.tolist()
    while pending:
        current=pending.pop()
        group=[current]
        for j in group:
            candidates=[i for i in pending if adj[j][i]]
            group.extend(candidates)
            pending.difference_update(candidates)
        groups.append(group)
    def key(group):
        canonical=min(tuple(round((float(v)+180)%360-180,7) for v in records[i]['command_joint_deg']) for i in group)
        return hashlib.sha256(repr(canonical).encode('ascii')).digest()
    return sorted(groups,key=key)


def as_query(row):
    return {k:row[k] for k in ('command_joint_deg','target_pose','load_group','nominal_flange_pose') if k in row}


def field_coverage(field):
    mask = field["observed_mask"]
    return sum(mask)/len(mask) if isinstance(mask,list) else float(mask)


def coverage_by_query(inputs):
    scene=inputs["scene"]
    keys=("installation_translation_mm","installation_rotation_wxyz","joint_offset_deg","joint_compliance_rad_per_nm")
    known_scene=sum(field_coverage(scene[k]) for k in keys)/len(keys)
    loads={g:(field_coverage(f["mass_kg"])+field_coverage(f["com_flange_mm"]))/2
           for g,f in inputs["load_groups"].items()}
    return [.75*known_scene+.25*loads[q["load_group"]] for q in inputs["query"]]


def support_identity(inputs):
    rows=inputs["support"]
    groups={r["load_group"]:inputs["load_groups"][r["load_group"]] for r in rows}
    observed={"scene":inputs["scene"],"support":rows,"load_groups":groups}
    stable=json.dumps(observed,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    return hashlib.sha256(stable).hexdigest()


class SceneModel(PhysicalModel):
    def __init__(self, width=48, nonlinear=True, tangent=True, robust=True, evidence=True, residual_mode="risk"):
        super().__init__(width=width,nonlinear=nonlinear,tangent=tangent,robust=robust,residual_mode=residual_mode)
        self.direct=RobustConnectionPrior()
        self.evidence=evidence
        self.log_evidence_temperature=nn.Parameter(torch.tensor(0.0))

    @torch.no_grad()
    def support_risks(self,inputs,groups):
        support=inputs['support']
        rows=[]
        for fold in range(min(3,len(groups))):
            selected=groups[fold::3]
            held=[i for group in selected for i in group]
            used=set(held)
            split=dict(inputs,support=[r for i,r in enumerate(support) if i not in used],query=[as_query(support[i]) for i in held])
            physical=super().forward(split)['total'][:,:3]
            direct=self.direct(split)['residual_mm'][len(split['support']):]
            measured=physical.new_tensor([support[i]['total_position_error_mm'] for i in held])
            errors=torch.stack(((physical-measured).abs().mean(1),(direct-measured).abs().mean(1)),dim=1)
            # Each pose group receives one vote across mass levels and repetitions.
            offset=0
            for group in selected:
                rows.append(errors[offset:offset+len(group)].mean(0))
                offset+=len(group)
        return torch.stack(rows).mean(0)

    @torch.no_grad()
    def condition(self,inputs):
        """Cache the observation-only cross-fitted risks for fixed deployed weights."""
        if self.training:
            raise RuntimeError("Support caches require eval() with frozen weights")
        rows=inputs["support"]
        groups=pose_groups(rows)
        support_layout=dict(inputs,load_groups={r["load_group"]:inputs["load_groups"][r["load_group"]] for r in rows})
        risks=self.support_risks(support_layout,groups) if self.evidence and len(groups)>=3 else None
        return {"model_instance":id(self),"weight_versions":tuple(p._version for p in self.parameters()),
                "support_sha256":support_identity(inputs),"group_count":len(groups),"risks":risks}

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        output=super().forward(inputs,return_diagnostics)
        if not self.evidence or not inputs['support']:
            return output
        cover=coverage_by_query(inputs)
        if all(v==1. for v in cover) and not return_diagnostics:
            return output
        if support_cache is not None:
            if self.training or support_cache["model_instance"]!=id(self) or support_cache["weight_versions"]!=tuple(p._version for p in self.parameters()) or support_cache["support_sha256"]!=support_identity(inputs):
                raise ValueError("Stale support cache")
            group_count=support_cache["group_count"];risks=support_cache["risks"]
        else:
            groups=pose_groups(inputs["support"])
            group_count=len(groups)
            risks=self.support_risks(inputs,groups) if group_count>=3 else None
        if group_count<3:
            if return_diagnostics:output["diagnostics"]["risk_groups"]=group_count
            return output
        coverage=risks.new_tensor(cover)[:,None]
        temperature=self.log_evidence_temperature.exp().clamp(.1,5.)
        log_odds=temperature*math.sqrt(group_count)*torch.log((risks[0]+.001)/(risks[1]+.001))
        weight=(1.-coverage)*torch.sigmoid(log_odds)
        direct=self.direct(inputs)['residual_mm'][len(inputs['support']):]
        difference=weight*(direct-output['total'][:,:3])
        coords=inputs['scene']['coordinate_system']
        reference=coords.get('installation_parameter_reference')
        transfer=torch.zeros_like(difference)
        if coords['output_frame']=='actual_base' and reference is not None:
            base=quat_rot(difference.new_tensor(reference['nominal_base_orientation_wxyz']))
            value=output['completion']['scene']['installation_rotation_wxyz']['estimate']
            D=base.T@quat_rot(value)@base
            transfer=.5*(difference-difference@D.T)
        parts=output['parts']
        zeros=torch.zeros_like(difference)
        pc=torch.stack((transfer,zeros,zeros,difference-transfer),dim=1)
        output['parts']=parts+torch.cat((pc,torch.zeros_like(pc)),dim=2)
        output['total']=output['parts'].sum(1)
        if return_diagnostics:
            output['diagnostics'].update(risk_groups=group_count,physical_risk_mm=risks[0].item(),
                 direct_risk_mm=risks[1].item(),direct_weight=weight.mean().item(),direct_weight_per_query=weight.detach().flatten().tolist(),known_fraction=coverage.mean().item(),
                 corrected_unknown_mm=(difference-transfer).detach().norm(dim=1).mean().item())
        return output

