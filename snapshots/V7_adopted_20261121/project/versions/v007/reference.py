"""Nominal FK and controller-command TCP difference using public nominal fields."""
import torch
from geometry import quat_rot,skew


def nominal_reference(inputs,ref):
    rows=inputs['support']+inputs['query']
    q=torch.deg2rad(ref.new_tensor([r['command_joint_deg'] for r in rows]))
    commanded=ref.new_tensor([r['target_pose']['position_mm'] for r in rows])
    model=inputs['scene']['robot_nominal']
    coords=inputs['scene']['coordinate_system']
    n=len(rows)
    eye=torch.eye(3,dtype=q.dtype,device=q.device)
    r=quat_rot(ref.new_tensor(coords['nominal_base_orientation_wxyz'])).expand(n,3,3)
    t=ref.new_tensor(coords['nominal_base_position_mm']).expand(n,3)/1000
    def turn(axis,angle):
        X=skew(axis)
        return eye+angle.sin()[:,None,None]*X+2*(angle/2).sin().square()[:,None,None]*(X@X)
    if all(k in model for k in ('joint_axes_at_zero','joint_origins_at_zero_mm','nominal_tcp_at_zero_position_mm')):
        axes=torch.nn.functional.normalize(ref.new_tensor(model['joint_axes_at_zero']),dim=-1)
        origins=ref.new_tensor(model['joint_origins_at_zero_mm'])/1000
        for j in range(6):
            R=turn(axes[j],q[:,j])
            t=t+(r@((eye-R)@origins[j])[...,None]).squeeze(-1)
            r=r@R
        tcp=ref.new_tensor(model['nominal_tcp_at_zero_position_mm'])/1000
    elif len(model.get('joint_frames',[]))==6 and model.get('geometry_available') is True and 'last_body_to_tcp_matrix_m' in model:
        # This description is expressed in the robot base; prefer an independently
        # verified home screw model for native assets with imported root corrections.
        for j,f in enumerate(model['joint_frames']):
            parent=ref.new_tensor(f['parent_to_joint_matrix_m'])
            child=ref.new_tensor(f['child_to_joint_matrix_m'])
            a=torch.nn.functional.normalize(ref.new_tensor(f['axis_in_joint_frame']),dim=0)
            origin=t+r@parent[:3,3]
            r=r@parent[:3,:3]@turn(a,q[:,j])@child[:3,:3].T
            t=origin-r@child[:3,3]
        tcp=ref.new_tensor(model['last_body_to_tcp_matrix_m'])[:3,3]
    else:
        return None
    return 1000*(t+r@tcp)-commanded

