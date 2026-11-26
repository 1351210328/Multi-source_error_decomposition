"""Deterministic analytic scene augmentation for an independent smooth remainder.

Reuses a physical identity's coefficients across all support/query views. Source
measurements and calibration targets stay private. Extension labels carry a unique
mechanism tag; base v4 remains available as an independently scored evaluation.
"""
from hashlib import sha256
from copy import deepcopy
import torch

from geometry import chain, quat_rot, qlog, qexp, relative_wxyz
from tangent import calibration_tangents


def product(a,b):
    w,u=a[...,:1],a[...,1:]
    t,v=b[...,:1],b[...,1:]
    return torch.cat((w*t-(u*v).sum(-1,keepdim=True),w*v+t*u+torch.cross(u,v,dim=-1)),-1)


def with_geometric_remainder(task, process_seed=310031, std_mm=0.25):
    """One new synthetic mechanism per fixed scene with equivalent tip scale std_mm.

    This is an additive contribution in the shared rotation-vector attribution chart
    with translation in mm and angle in degrees. It is not an Isaac native replay.
    """
    if not (0 < std_mm < 5):
        raise ValueError('Expected a positive small-perturbation scale in mm')
    if task['metadata'].get('mechanism_extension'):
        raise ValueError('Cannot add an extension twice')
    out=deepcopy(task)
    inputs=out['inputs']
    rows=inputs['support']+inputs['query']
    scene=inputs['scene']
    sid=task['metadata'].get('physical_instance_id') or task['metadata']['scene_id']
    digest=sha256(('calibration-tangent-v1|'+str(process_seed)+'|'+sid).encode()).digest()
    seed=int.from_bytes(digest[:8],'big')%(2**63-1)
    local=torch.Generator(device='cpu').manual_seed(seed)
    q=torch.deg2rad(torch.tensor([r['command_joint_deg'] for r in rows],dtype=torch.float64))
    reach=scene['robot_nominal']['reach_reference_mm']
    pos=q.new_tensor([r['target_pose']['position_mm'] for r in rows])/1000
    quat=q.new_tensor([r['target_pose']['orientation_wxyz'] for r in rows])
    rot=quat_rot(quat)
    _,origins,_,available,frames=chain(q,pos,scene)
    if not available:
        raise ValueError('Nominal model required by perturbation generator')
    T=calibration_tangents(pos,rot,origins,frames,reach)
    gamma=torch.randn(T.shape[-1],dtype=q.dtype,generator=local)*std_mm
    delta=T@gamma
    dw=delta[:,3:]/reach
    deg=torch.rad2deg(dw)
    for i,row in enumerate(inputs['support']):
        row['total_position_error_mm']=(delta[i,:3]+q.new_tensor(row['total_position_error_mm'])).tolist()
        actual=row['actual_orientation_wxyz']
        if actual['observed_mask']:
            old=qlog(relative_wxyz(q.new_tensor(actual['value']),quat[i]))
            updated=product(qexp(old+dw[i]),quat[i])
            updated=updated if updated[0]>=0 else -updated
            actual['value']=updated.tolist()
    for qi,tgt in enumerate(out['targets']['query']):
        i=qi+len(inputs['support'])
        dp=delta[i,:3]
        for key in ('total_position_mean_mm','total_position_observed_mm'):
            tgt[key]=(q.new_tensor(tgt[key])+dp).tolist()
        tgt['total_orientation_rotvec_deg']=(q.new_tensor(tgt['total_orientation_rotvec_deg'])+deg[i]).tolist()
        unknown=tgt['contributions']['unknown']
        unknown['position_mean_mm']=(q.new_tensor(unknown['position_mean_mm'])+dp).tolist()
        unknown['orientation_rotvec_deg']=(q.new_tensor(unknown['orientation_rotvec_deg'])+deg[i]).tolist()
    out['metadata']['mechanism_extension']={'name':'calibration-tangent-v1','std_mm':std_mm,
        'process_seed':process_seed,'parent_physical_scene':sid,'coefficient_seed':seed,
        'definition':'additive unknown contribution in reference rotvec chart; base native geometry unchanged'}
    return out

