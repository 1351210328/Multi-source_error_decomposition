"""Scalar contrast coefficients applied to covariant source vectors (mm and deg)."""
import math
import torch
from torch import nn
from geometry import qlog,relative_wxyz


FEATURES=40


def fraction(block):
    mask=block["observed_mask"]
    return sum(mask)/len(mask) if isinstance(mask,list) else float(mask)


def paired_contrast(inputs,query_angles,ref):
    """A support-only local estimate of observed within-pose, between-load contrasts."""
    by_pose={}
    rows=inputs["support"]
    queries=inputs["query"]
    for row in rows:
        pose=tuple(row["command_joint_deg"])
        by_pose.setdefault(pose,{}).setdefault(row["load_group"],[]).append(row)
    # Use only genuinely paired conditions; repeats first reduce within group.
    paired=[(p,groups) for p,groups in by_pose.items() if len(groups)>1]
    contrast=ref.new_zeros(len(queries),6)
    quality=ref.new_zeros(len(queries),2)
    if not paired:return contrast,quality
    evidence={}
    for p,groups in paired:
        values={};rotations={}
        for token,observations in groups.items():
            values[token]=ref.new_tensor([r["total_position_error_mm"] for r in observations]).mean(0)
            measured=[r for r in observations if r.get("actual_orientation_wxyz",{}).get("observed_mask",0)==1 and r["target_pose"].get("orientation_available",True)]
            if measured:
                actual=ref.new_tensor([r["actual_orientation_wxyz"]["value"] for r in measured])
                nominal=ref.new_tensor([r["target_pose"]["orientation_wxyz"] for r in measured])
                rotations[token]=torch.rad2deg(qlog(relative_wxyz(actual,nominal))).mean(0)
        mean_pos=torch.stack(list(values.values())).mean(0)
        mean_rot=torch.stack(list(rotations.values())).mean(0) if len(rotations)>1 else None
        for token,y in values.items():
            rot_available=mean_rot is not None and token in rotations
            rot=rotations[token]-mean_rot if rot_available else torch.zeros_like(y)
            evidence.setdefault(token,[]).append((p,torch.cat([y-mean_pos,rot]),rot_available))
    query_tokens={}
    for idx,row in enumerate(queries):query_tokens.setdefault(row["load_group"],[]).append(idx)
    for token,ids in query_tokens.items():
        if token not in evidence:continue
        items=evidence[token]
        angles=torch.deg2rad(ref.new_tensor([p for p,_,_ in items]))
        diff=(query_angles[ids,None,:]-angles[None,:,:])*.5
        w=(-2*diff.sin().square().sum(-1)).exp()
        obs=torch.stack([v for _,v,_ in items]);orient=ref.new_tensor([b for _,_,b in items])
        wr=w*orient[None]
        # Unit-prior shrinkage means distant paired poses exert little influence.
        sw=w.sum(1,keepdim=True);sr=wr.sum(1,keepdim=True)
        contrast[ids]=torch.cat([(w@obs[:,:3])/(1+sw),(wr@obs[:,3:])/(1+sr)],1)
        quality[ids]=torch.cat([sw/(1+sw),sr/(1+sr)],1)
    return contrast,quality


def encode_refinement(inputs,parts):
    scene=inputs["scene"];loads=inputs["load_groups"]
    query=inputs["query"];support=inputs["support"];n=len(query)
    nominal=scene["robot_nominal"]
    reach=float(nominal["reach_reference_mm"]);rating=max(float(nominal["rated_payload_kg"]),.001)
    actual_base=scene["coordinate_system"]["output_frame"] in ("actual_base","base","robot_base","robot_base_frame")
    keys=("installation_translation_mm","installation_rotation_wxyz","joint_offset_deg","joint_compliance_rad_per_nm")
    known=[fraction(scene[k]) for k in keys]
    q=torch.deg2rad(parts.new_tensor([r["command_joint_deg"] for r in query]))
    qcount=len({tuple(r["command_joint_deg"]) for r in support})
    y=parts.new_tensor([r["total_position_error_mm"] for r in support]).reshape(-1,3)
    obs_rms=float(y.square().sum(1).mean().sqrt()) if support else 0.
    ori=sum(r.get("actual_orientation_wxyz",{}).get("observed_mask",0)==1 for r in support)/max(1,len(support))
    scene_features=parts.new_tensor([*known,float(actual_base),math.log1p(rating)/4,math.log(max(1.,reach)/1000.),
                                 len(support)/64,qcount/64,ori,math.log1p(obs_rms)]).expand(n,-1)
    contrast,confidence=paired_contrast(inputs,q,parts)
    loadx=[];mov=[]
    for row in query:
        load=loads[row["load_group"]];mass=load["mass_kg"];mass_known=fraction(mass);com_known=fraction(load["com_flange_mm"])
        value=mass["value"];value=value[0] if isinstance(value,list) else value
        m=float(value) if mass_known else 0.
        loadx.append([m/rating,mass_known,com_known])
        # For a known zero mass there is no payload gravity response to reallocate.
        mov.append([0. if actual_base else 1.-min(known[0],known[1]),1.-known[2],
                    0. if mass_known==1 and m==0. else 1.-min(known[3],mass_known,com_known)])
    # All data-driven scalars are norms or angles of commanded joints. Geometric
    # vectors transform with the frozen model's common output reference frame.
    source_norms=torch.linalg.vector_norm(parts.reshape(n,4,2,3),dim=-1)
    scale=parts.new_tensor([1.,reach*math.pi/180.])
    scaled=(source_norms*scale).log1p().reshape(n,8)
    contrast_norm=(contrast.reshape(n,2,3).norm(dim=-1)*scale).log1p()
    target_orientation=parts.new_tensor([[float(r["target_pose"].get("orientation_available",True))] for r in query])
    info=torch.cat((q.sin(),q.cos(),scene_features,parts.new_tensor(loadx),scaled,contrast_norm,confidence,target_orientation,
                    confidence[:,:1]*parts.new_tensor(mov)[:,2:3]),dim=1)
    if info.shape[1]!=FEATURES:raise ValueError("Incompatible public feature dimensions")
    return info,parts.new_tensor(mov),contrast


class SourceAllocation(nn.Module):
    def __init__(self,width=32,use_contrast=True):
        super().__init__()
        self.use_contrast=use_contrast
        self.weights=nn.Sequential(nn.Linear(FEATURES,width),nn.SiLU(),nn.Linear(width,30))
        nn.init.zeros_(self.weights[-1].weight)
        nn.init.zeros_(self.weights[-1].bias)

    def apply_cached(self,parts,features,movable,vectors):
        n=len(parts)
        if not self.use_contrast:
            features=features.clone()
            features[:,-6:-2]=0
            features[:,-1]=0
            vectors=torch.zeros_like(vectors)
        bank=torch.cat([parts,vectors[:,None,:]],1).reshape(n,5,2,3)
        coefficients=.5*self.weights(features).reshape(n,3,5,2).tanh()
        allocation=torch.einsum("njbd,nbda->njda",coefficients,bank)
        allocation=allocation.reshape(n,3,6)*movable[:,:,None]
        correction=torch.cat([allocation,-allocation.sum(1,keepdim=True)],1)
        return parts+correction
