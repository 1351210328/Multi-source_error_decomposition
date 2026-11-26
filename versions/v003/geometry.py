"""Nominal serial-chain kinematics in the declared output frame. SI internally."""
import torch
import torch.nn.functional as F


def skew(v):
    x,y,z = v.unbind(-1)
    a = torch.zeros_like(x)
    return torch.stack((a,-z,y,z,a,-x,-y,x,a),-1).reshape(*v.shape[:-1],3,3)


def quat_rot(q):
    q = F.normalize(q,dim=-1)
    w, v = q[...,0:1], q[...,1:]
    A = skew(v)
    return torch.eye(3, device=q.device) + 2*(w[...,None]*A + A@A)


def qlog(q):
    q = F.normalize(q,dim=-1)
    q = torch.where(q[...,0:1]<0,-q,q)
    v=q[...,1:]
    norm=v.norm(dim=-1,keepdim=True)
    return v*(2*torch.atan2(norm,q[...,0:1])/norm.clamp_min(1e-8)).where(norm>1e-8,2*torch.ones_like(norm))


def qexp(v):
    angle=v.norm(dim=-1,keepdim=True)
    return torch.cat((torch.cos(angle/2),.5*torch.sinc(angle/(2*torch.pi))*v),-1)


def relative_wxyz(actual, nominal):
    w,u=actual[...,:1],actual[...,1:]
    t,v=nominal[...,:1],nominal[...,1:]
    return torch.cat((w*t+(u*v).sum(-1,keepdim=True),
                      t*u-w*v-torch.cross(u,v,dim=-1)),dim=-1)


def chain(q, target, scene):
    # Native files describe each revolute joint by frames on both adjacent bodies.
    # target XYZ is the command, in m, used as the lever endpoint.
    make=q.new_tensor
    n=scene['robot_nominal']
    cs=scene['coordinate_system']
    rb=quat_rot(make(cs['nominal_base_orientation_wxyz']))
    tb=make(cs['nominal_base_position_mm'])*.001
    frames=n.get('joint_frames') or []
    if len(frames)!=6 or n.get('geometry_available',True) is False:
        return q.new_zeros(len(q),6,3),q.new_zeros(len(q),6,3),tb,False,target
    r=rb.expand(len(q),3,3)
    t=tb.expand(len(q),3)
    axes,offs=[],[]
    for j,f in enumerate(frames):
        p=make(f['parent_to_joint_matrix_m'])
        c=make(f['child_to_joint_matrix_m'])
        jp=t+(r@p[:3,3])
        jr=r@p[:3,:3]
        u=F.normalize(make(f['axis_in_joint_frame']),dim=0)
        axis=jr@u
        axes.append(axis)
        offs.append(jp)
        A=skew(u)
        angle=q[:,j,None,None]
        rot=torch.eye(3,device=q.device)+torch.sin(angle)*A+(1-torch.cos(angle))*(A@A)
        r=jr@rot@c[:3,:3].T
        t=jp-r@c[:3,3]
    tool=make(n["last_body_to_tcp_matrix_m"])
    nominal_tip=t+r@tool[:3,3]
    return torch.stack(axes,1),torch.stack(offs,1),tb,True,nominal_tip

