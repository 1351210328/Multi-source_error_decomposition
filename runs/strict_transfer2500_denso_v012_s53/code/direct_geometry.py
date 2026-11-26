"""Mask-safe conditional TCP position residual from fixed link errors and static flex.

All public task fields come from inputs; support_mean_mm is an optional upstream
prediction evaluated at support and query coordinates. Learnable scales support
end-to-end simulation training. No real-site gradient or test labels are used.
"""
import math
import torch
from torch import nn


def rotation_wxyz(q):
    q = torch.nn.functional.normalize(q, dim=-1)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), dim=-1).reshape(*q.shape[:-1],3,3)


def axis_rotation(a, angle):
    zero=a.new_zeros(())
    x,y,z=a.unbind()
    A=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero)).reshape(3,3)
    return torch.eye(3,device=a.device,dtype=a.dtype) + angle.sin()[:,None,None]*A + (1-angle.cos())[:,None,None]*(A@A)


def link_features(inputs, ref):
    """Features B have shape [points, world axes of displacement, shared parameters]."""
    scene=inputs['scene'];model=scene['robot_nominal']
    rows=inputs['support']+inputs['query'];count=len(rows)
    q=torch.deg2rad(ref.new_tensor([r['command_joint_deg'] for r in rows]))
    p=ref.new_tensor([r['target_pose']['position_mm'] for r in rows])/1000
    eye=torch.eye(3,device=ref.device,dtype=ref.dtype)
    I=eye.expand(count,3,3)
    frames=model.get('joint_frames',[])
    if len(frames)!=6 or not model.get('geometry_available',True):
        # Valid for compatibility with sparse old schemas. New KUKA adapters supply all 6 joints.
        s=max(len(inputs['support']),1)
        x=torch.cat((torch.ones_like(p[:,:1]), p-p[:s].mean(0), q.sin(),q.cos()),dim=1)
        return torch.einsum('nk,nij->nijk',x,I).flatten(2),p.new_zeros(count,3,0)
    datum=scene['coordinate_system']
    r=rotation_wxyz(ref.new_tensor(datum['nominal_base_orientation_wxyz'])).expand(count,3,3)
    t=ref.new_tensor(datum['nominal_base_position_mm']).expand(count,3)/1000
    axes=[]; origins=[]; child_rotations=[]; static=[I]
    for j,f in enumerate(frames):
        parent=ref.new_tensor(f['parent_to_joint_matrix_m'])
        child=ref.new_tensor(f['child_to_joint_matrix_m'])
        a=torch.nn.functional.normalize(ref.new_tensor(f['axis_in_joint_frame']),dim=0)
        origin=t+r@parent[:3,3]
        joint_rot=r@parent[:3,:3]
        axis=joint_rot@a
        # All three translational and angular perturbations of each connection:
        # parent basis, with rotation applied about this joint origin.
        directions=r.transpose(-1,-2)
        angular=torch.cross(directions,(p-origin)[:,None,:].expand_as(directions),dim=-1)
        static.extend((r,angular.transpose(-1,-2)))
        axes.append(axis);origins.append(origin)
        r=joint_rot@axis_rotation(a,q[:,j])@child[:3,:3].T
        t=origin-r@child[:3,3]
        child_rotations.append(r)
    # Unknown fixed terminal TCP offset uses a full isotropic three-dimensional prior.
    static.append(r)
    gravity=ref.new_tensor(datum.get('scene_frame',{}).get('gravity_m_s2',[0,0,-9.81]))
    gravity=torch.nn.functional.normalize(gravity,dim=0)
    flex=[]
    for j in range(6):
        jac=torch.cross(axes[j],p-origins[j],dim=-1)
        for k in range(j,6):
            d=torch.cat(((origins[k]-origins[j])[:,:,None],child_rotations[k]),dim=-1).transpose(1,2)
            torque=(torch.cross(axes[j][:,None,:].expand_as(d),d,dim=-1)*gravity).sum(-1)
            flex.append(jac[:,:,None]*torque[:,None,:])
    return torch.cat(static,dim=-1),torch.cat(flex,dim=-1)


class RobustConnectionPrior(nn.Module):
    """Conditional residual solver with shared learned ridge, flex scale, and Huber cutoff."""
    def __init__(self, ridge=3e-4, flex_amplitude=.08, huber_cutoff=.5, iterations=12, affine_amplitude=.1):
        super().__init__()
        self.log_ridge=nn.Parameter(torch.tensor(math.log(ridge)))
        self.log_flex=nn.Parameter(torch.tensor(math.log(flex_amplitude)))
        self.log_cutoff=nn.Parameter(torch.tensor(math.log(huber_cutoff)))
        self.log_affine=nn.Parameter(torch.tensor(math.log(affine_amplitude)))
        self.iterations=iterations

    def forward(self,inputs,support_mean_mm=None):
        ref=self.log_ridge.double()
        B,G=link_features(inputs,ref)
        n=len(inputs['support'])
        rows=inputs['support']+inputs['query']
        pos=ref.new_tensor([r['target_pose']['position_mm'] for r in rows])/1000
        centered=pos-pos[:max(n,1)].mean(0)
        identity=torch.eye(3,device=ref.device,dtype=ref.dtype)
        affine=torch.einsum('ij,nk->nijk',identity,centered).flatten(2)
        D=torch.cat((B,self.log_flex.double().clamp(-6,2).exp()*G,self.log_affine.double().clamp(-6,2).exp()*affine),dim=-1)
        if not n:return {'residual_mm':D.new_zeros(len(D),3).to(self.log_ridge.dtype),'support_weights':ref.new_zeros(0),'scale_mm':ref.new_zeros(())}
        y=ref.new_tensor([r['total_position_error_mm'] for r in inputs['support']])
        if support_mean_mm is not None:y=y-support_mean_mm[:n].double()
        # Work in support space only when observations are fewer than coefficients.
        X=D[:n].flatten(0,1)
        ridge=self.log_ridge.double().clamp(-12,4).exp()
        cutoff=self.log_cutoff.double().clamp(-3,3).exp()
        weights=torch.ones(n,device=ref.device,dtype=ref.dtype); scale=ref.new_tensor(1.)
        # Detaching the influence function treats IRLS as fixed robust weights in backward
        # only if the caller explicitly wraps in no_grad. Default retains the complete graph.
        for k in range(self.iterations):
            wr=weights.repeat_interleave(3)
            if X.shape[0]<=X.shape[1]:
                K=X@X.T+torch.diag(ridge/wr)
                beta=X.T@torch.linalg.solve(K,y.flatten())
            else:
                K=X.T@(wr[:,None]*X)+ridge*torch.eye(X.size(1),device=ref.device,dtype=ref.dtype)
                beta=torch.linalg.solve(K,X.T@(wr*y.flatten()))
            e=y-D[:n]@beta
            magnitude=e.square().mean(-1).clamp_min(1e-24).sqrt()
            # Median interpolation is symmetric under arbitrary support reorderings.
            scale=(torch.quantile(magnitude,.5)/.889).clamp_min(.001)
            if k+1<self.iterations:weights=(cutoff*scale/magnitude).clamp(max=1,min=1e-6)
        return {'residual_mm':(D@beta).to(self.log_ridge.dtype),'support_weights':weights,'scale_mm':scale}
