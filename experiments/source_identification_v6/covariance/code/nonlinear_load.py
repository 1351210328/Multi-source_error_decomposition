"""Support-only nonlinear load-compliance evidence in output-frame coordinates."""
from collections import defaultdict
import math
import torch
from geometry import chain,quat_rot,qlog,relative_wxyz
from physical_model import field


def fit(X,y):
    # Dimensionless peak nonlinear compliance fractional change prior of order one.
    # Absolute mm noise floor prevents a single ill-conditioned contrast dominating.
    eye=torch.eye(X.shape[1],dtype=X.dtype,device=X.device)
    noise=.05
    H=X.T@X+noise**2*eye
    c=torch.linalg.solve(H,X.T@y)
    return c.clamp(-3,3)

@torch.no_grad()
def candidate(inputs,ref):
    s=inputs["scene"];support=inputs["support"];query=inputs["query"];rows=support+query;ns=len(support)
    n=len(rows);blank=ref.new_zeros(len(query),6)
    geo=s["robot_nominal"];frame=s["coordinate_system"];ngroups=defaultdict(list)
    for i,r in enumerate(support):ngroups[tuple(r["command_joint_deg"])].append(i)
    # The support set is unordered. Canonical pose and token ordering gives fixed
    # folds under arbitrary permutations of arrivals and load-group records.
    paired=[ngroups[q] for q in sorted(ngroups)
            if len({rows[i]["load_group"] for i in ngroups[q]})>1]
    if len(paired)<4:return blank,ref.new_zeros(3)
    ref=ref.double()
    C,Cmask=field(s["joint_compliance_rad_per_nm"],6,ref)
    if not Cmask.bool().all():return blank,ref.new_zeros(3).to(blank)
    load=inputs["load_groups"];known={};mass={};com={}
    for t,v in load.items():
        m,km=field(v["mass_kg"],1,ref);c,kc=field(v["com_flange_mm"],3,ref)
        known[t]=bool(km.bool().all() and kc.bool().all())
        mass[t]=m[0];com[t]=c*.001
    if not any(known.values()):return blank,ref.new_zeros(3).to(blank)
    pose_groups=[]
    for ids in paired:
        by_token=defaultdict(list)
        for i in ids:
            token=rows[i]["load_group"]
            if known[token]:by_token[token].append(i)
        if len({float(mass[t]) for t in by_token})<2:continue
        pose_groups.append([by_token[t] for t in sorted(by_token)])
    if len(pose_groups)<4:return blank,ref.new_zeros(3).to(blank)
    q=torch.deg2rad(ref.new_tensor([r["command_joint_deg"] for r in rows]))
    p=ref.new_tensor([r["target_pose"]["position_mm"] for r in rows])*.001
    axes,origins,_,has,_=chain(q.float(),p.float(),s)
    axes=axes.double();origins=origins.double()
    if not has:return blank,ref.new_zeros(3).to(blank)
    reach=max(geo["reach_reference_mm"]*.001,1e-4);rated=max(geo["rated_payload_kg"],1e-4)
    flange=[r.get("nominal_flange_pose",r["target_pose"]) for r in rows]
    fp=ref.new_tensor([v["position_mm"] for v in flange])*.001
    fr=quat_rot(ref.new_tensor([v["orientation_wxyz"] for v in flange]))
    com_abs=fp+(fr@torch.stack([com[r["load_group"]] for r in rows])[:,:,None]).squeeze(-1)
    g=ref.new_tensor(frame.get("scene_frame",{}).get("gravity_m_s2",[0,0,-9.81]))
    declared=frame.get("installation_parameter_reference") if frame["output_frame"] in ("actual_base","base","robot_base","robot_base_frame") else None
    if declared:
        g=quat_rot(ref.new_tensor(declared["nominal_base_orientation_wxyz"])).T@ref.new_tensor(declared.get("scene_frame",{}).get("gravity_m_s2",[0,0,-9.81]))
    tau=(torch.cross(axes,com_abs[:,None]-origins,dim=-1)*g).sum(-1)*torch.stack([mass[r["load_group"]] for r in rows])[:,None]
    # displacement and lever-equivalent orientation in mm per rad of joint deflection.
    J=torch.cat([1000.*torch.cross(axes,p[:,None]-origins,dim=-1),1000.*reach*axes],dim=-1).transpose(1,2)
    nominal=J@(tau*C)[:,:,None]
    # One scalar shared effective coefficient plus joint-specific perturbations,
    # with identifiability controlled by the actual weighted Gram matrix.
    ratio=tau.abs()/(rated*g.norm().clamp_min(1e-8)*reach)
    features=J*(C*tau*ratio)[:,None,:]
    X=torch.cat((features.sum(-1,keepdim=True),.5*features),-1)
    ypos=ref.new_tensor([r["total_position_error_mm"] for r in support])
    quat=ref.new_tensor([r.get("actual_orientation_wxyz",{}).get("value") or [1,0,0,0] for r in support])
    nominal_quat=ref.new_tensor([r["target_pose"]["orientation_wxyz"] for r in support])
    y=torch.cat([ypos,1000.*reach*qlog(relative_wxyz(quat,nominal_quat))],1)-nominal[:ns,:,0]
    orientation=[r.get("actual_orientation_wxyz",{}).get("observed_mask",0)==1 and r["target_pose"].get("orientation_available",True) for r in support]
    blocks=[]
    for groups in pose_groups:
        dims=6 if all(orientation[i] for ids in groups for i in ids) else 3
        xx=torch.stack([X[ids,:dims,:].mean(0) for ids in groups]);yy=torch.stack([y[ids,:dims].mean(0) for ids in groups])
        blocks.append(((xx-xx.mean(0)).reshape(-1,X.shape[-1]),(yy-yy.mean(0)).flatten()))
    A=torch.cat([x for x,_ in blocks]);v=torch.cat([v for _,v in blocks])
    # Held-pose evidence for curvature. Identical poses/loads never cross fold.
    gains=[];move=[]
    for fold in range(3):
        train=[d for j,d in enumerate(blocks) if j%3!=fold]
        c=fit(torch.cat([x for x,_ in train]),torch.cat([v for _,v in train]))
        for xx,yy in blocks[fold::3]:
            step=xx@c
            gains.append(yy.abs().mean()-(yy-step).abs().mean());move.append(step.abs().mean())
    gains=torch.stack(gains);move=torch.stack(move)
    lower=gains.mean()-.5*gains.std(unbiased=False)/math.sqrt(len(gains))
    conf=(lower/(move.mean()+.002)).clamp(0,1)
    c=fit(A,v)
    pred=(X[ns:]@c)*ref.new_tensor([1.]*3+[180/(math.pi*1000.*reach)]*3)
    query_known=ref.new_tensor([known[r["load_group"]] for r in query])[:,None]
    return (pred*query_known).to(blank),torch.stack((conf,gains.mean(),move.mean())).to(blank)
