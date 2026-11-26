"""Rigid-joint calibration tangents and nonlinear three-mechanism attributions."""
import math
import torch
from geometry import skew, quat_rot, qexp


def calibration_tangents(pos, rot, origins, frames, reach):
    batch=len(pos)
    iw=torch.eye(3,device=pos.device).expand(batch,3,3)
    if frames is None:
        frames=iw[:,None]
        origins=pos[:,None]*0
    radius=(pos[:,None]-origins)*(1000./reach)
    spin=-skew(radius)@frames
    zeros=torch.zeros_like(frames)
    translation=torch.cat((frames,zeros),dim=2)
    rotation=torch.cat((spin,frames),dim=2)
    joint=torch.cat((translation,rotation),dim=-1).transpose(1,2).flatten(2)
    tool=torch.cat((rot,torch.zeros_like(rot)),dim=1)
    return torch.cat((joint,tool),-1)


def incremental_mechanisms(q, pos, ori, axes, origins, base, theta, c, mass, com, gravity, reach, base_frame, flange_pos, flange_rot, base_delta=None):
    """Product of spatial revolute perturbations about nominal joint axes.

    All eight switch states share the commanded TCP and flange frames. Load torque
    is iterated on the perturbed chain. Outputs position mm and angle L*rad.
    """
    n=len(q)
    b=q.new_tensor([(i&1)>0 for i in range(8)])[:,None,None]
    j=q.new_tensor([(i&2)>0 for i in range(8)])[:,None,None]
    ell=q.new_tensor([(i&4)>0 for i in range(8)])[:,None,None]
    driven=j*theta[6:12]/reach
    iid=torch.eye(3,device=q.device,dtype=q.dtype).expand(8,n,3,3)
    if base_frame:
        rb=iid
        shift=q.new_zeros(8,n,3)
    else:
        rb=quat_rot(qexp(b*theta[3:6]/reach)).expand(8,n,3,3)
        shift=b*theta[:3]*.001+base-(rb@base)
    def perturb(angle):
        r,t=rb,shift
        actual_axes, actual_origins=[],[]
        for i in range(6):
            a=axes[:,i];o=origins[:,i]
            actual_axes.append((r@a[...,None]).squeeze(-1))
            actual_origins.append((r@o[...,None]).squeeze(-1)+t)
            angle_i=angle[:,:,i,None,None]
            cross=skew(a)
            local=iid+torch.sin(angle_i)*cross+2*torch.sin(.5*angle_i).square()*(cross@cross)
            dt=((iid-local)@o[...,None])
            t=t+(r@dt).squeeze(-1)
            r=r@local
        return r,t,torch.stack(actual_axes,2),torch.stack(actual_origins,2)
    if base_delta is not None:
        g_states=gravity+(b*(base_delta.T@gravity-gravity))
        gravity=g_states[:,:,None,:]
    def turn(r,t,aa,oo):
        flange=(r@flange_pos[...,None]).squeeze(-1)+t
        fcom=flange+(r@flange_rot@com[...,None]).squeeze(-1)
        torque=(torch.cross(aa,fcom[:,:,None]-oo,dim=-1)*gravity).sum(-1)*mass[None,:,None]
        return driven+ell*torque*c
    # Evaluate relative displacements in float64 for micrometre-scale differences.
    angle=driven.expand(8,n,6)
    for _ in range(2):
        angle=turn(*perturb(angle))
    r,t,_,_=perturb(angle)
    trans=((r-iid)@pos[...,None]).squeeze(-1)+t
    v=torch.stack((r[...,2,1]-r[...,1,2],r[...,0,2]-r[...,2,0],r[...,1,0]-r[...,0,1]),-1)*.5
    sn=v.norm(dim=-1)
    cs=.5*(r.diagonal(dim1=-2,dim2=-1).sum(-1)-1)
    ang=torch.atan2(sn,cs)
    log=v*torch.where(sn>1e-9,ang/sn.clamp_min(1e-9),torch.ones_like(sn))[...,None]
    state=torch.cat((trans*1000.,log*reach),-1)
    parts=[]
    for i in range(3):
        contributions=[(state[mask|(1<<i)]-state[mask])*(1/3 if mask.bit_count() in (0,2) else 1/6) for mask in range(8) if not mask&(1<<i)]
        parts.append(sum(contributions))
    return torch.stack(parts,1)



def gravity_tangents(joint,axes,origins,frames,gravity):
    """Small deformation due to uncertain downstream static masses and moments."""
    if frames is None:
        return joint[:,:,:0]
    gravity=gravity/gravity.norm().clamp_min(1e-12)
    blocks=[]
    for j in range(6):
        for k in range(j,6):
            delta=origins[:,k]-origins[:,j]
            directions=torch.cat((delta[...,None],frames[:,k]),dim=-1).transpose(1,2)
            tau=(torch.cross(axes[:,j,None].expand_as(directions),directions,dim=-1)*gravity).sum(-1)
            blocks.append(joint[:,:,j,None]*tau[:,None,:])
    return torch.cat(blocks,dim=-1)
