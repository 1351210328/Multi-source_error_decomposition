"""Deterministic within-installation baselines. They only read a task's public inputs."""
import math
import torch
from torch import nn
from geometry import chain, quat_rot, qlog, relative_wxyz, skew


def supplied(block, default):
    value=block.get("value"); raw=value if isinstance(value,list) else [value]*len(default)
    mask=block.get("observed_mask",0);bits=mask if isinstance(mask,list) else [mask]*len(default)
    obs=torch.as_tensor(bits,dtype=torch.bool)
    result=default.clone()
    for j,bit in enumerate(bits):
        if bit:result[j]=float(raw[j])
    return result,obs


class Conventional(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.method=method
        if method=="robust_geometry":
            from robust_connection import RobustConnectionPrior
            self.robust=RobustConnectionPrior()

    def forward(self,inputs):
        scene=inputs["scene"];robot=scene["robot_nominal"]
        support=inputs["support"];rows=support+inputs["query"];n=len(support);count=len(rows)
        dtype=torch.float64
        def tensor(x):return torch.as_tensor(x,dtype=dtype)
        if self.method=="zero":
            parts=torch.zeros((count-n,4,6),dtype=dtype)
            return {"parts":parts,"total":parts.sum(1)}
        reach=max(float(robot["reach_reference_mm"]),1.);rated=max(float(robot["rated_payload_kg"]),.01)
        q=torch.deg2rad(tensor([r["command_joint_deg"] for r in rows]))
        p=tensor([r["target_pose"]["position_mm"] for r in rows])/1000
        quat=tensor([r["target_pose"]["orientation_wxyz"] for r in rows]);rot=quat_rot(quat)
        axes,origins,p0,_,_=chain(q,p,scene)
        eye=torch.eye(3,dtype=dtype).expand(count,3,3);z=torch.zeros_like(eye)
        base_frame=scene["coordinate_system"]["output_frame"] in ("actual_base","base","robot_base","robot_base_frame")
        b=torch.cat((torch.cat((eye,-skew((p-p0)*1000/reach)),dim=-1),torch.cat((z,eye),dim=-1)),dim=1)
        if base_frame:b=b*0
        j=torch.cat((torch.cross(axes,p[:,None]-origins,dim=-1).transpose(1,2)*1000/reach,
                     axes.transpose(1,2)),dim=1)
        masses=[];coms=[];mass_visible=[]
        for r in rows:
            g=inputs["load_groups"][r["load_group"]]
            m,mm=supplied(g["mass_kg"],tensor([rated*.25]));c,_=supplied(g["com_flange_mm"],tensor([0.,0.,50.]))
            masses.append(m[0]);mass_visible.append(mm[0]);coms.append(c/1000)
        mass=torch.stack(masses)
        flange_pos=tensor([r.get("nominal_flange_pose",r["target_pose"])["position_mm"] for r in rows])/1000
        flange_rot=quat_rot(tensor([r.get("nominal_flange_pose",r["target_pose"])["orientation_wxyz"] for r in rows]))
        center=flange_pos+(flange_rot@torch.stack(coms)[:,:,None]).squeeze(-1)
        gravity=tensor(scene["coordinate_system"].get("scene_frame",{}).get("gravity_m_s2",[0,0,-9.81]))
        torque=mass[:,None]*(torch.cross(axes,center[:,None]-origins,dim=-1)*gravity).sum(-1)
        cunit=1/(reach*reach/1000*rated*9.81)
        ell=j*(torque*reach*cunit)[:,None,:]
        H=torch.cat((b,j,ell),dim=-1)
        dt,dtm=supplied(scene["installation_translation_mm"],torch.zeros(3,dtype=dtype))
        br,brm=supplied(scene["installation_rotation_wxyz"],tensor([1.,0.,0.,0.]))
        dq,dqm=supplied(scene["joint_offset_deg"],torch.zeros(6,dtype=dtype))
        c,cm=supplied(scene["joint_compliance_rad_per_nm"],torch.zeros(6,dtype=dtype))
        prior=torch.cat((dt,reach*qlog(br),reach*torch.deg2rad(dq),c/cunit))
        fixed=torch.cat((dtm,brm[:3],dqm,cm))
        entries=torch.cat((q.sin(),q.cos(),(p-p0)*1000/reach,rot[:,:,:2].flatten(1),
                           (mass/rated)[:,None],torch.stack(mass_visible).double()[:,None]),1)
        has_physics=self.method in ("physical","physical_gp","robust_geometry")
        has_kernel=self.method in ("gp","physical_gp","robust_geometry")
        residual=torch.zeros((count,6),dtype=dtype)
        if not has_physics:
            H=torch.zeros_like(H);prior=torch.zeros_like(prior)
        if n:
            am=tensor([r["actual_orientation_wxyz"]["observed_mask"] for r in support]).bool()
            aq=tensor([r["actual_orientation_wxyz"]["value"] or [1,0,0,0] for r in support])
            y=torch.cat((tensor([r["total_position_error_mm"] for r in support]),
                         qlog(relative_wxyz(aq,quat[:n]))*reach),dim=1)
            keep=torch.cat((torch.ones((n,3),dtype=torch.bool),am[:,None].expand(n,3)),dim=-1)
            si,di=keep.nonzero(as_tuple=True);h=H[si,di];A=h*(~fixed)
            kernel=torch.exp(-torch.cdist(entries,entries[:n]).square()/8.) if has_kernel else torch.zeros((count,n),dtype=dtype)
            gram=A@A.T+kernel[si[:,None],si[None,:]]*(di[:,None]==di[None,:])
            coeff=torch.linalg.solve(gram+torch.eye(len(si),dtype=dtype)*.0025,y[si,di]-h@prior)
            prior=prior+(~fixed)*(A.T@coeff)
            residual=(kernel[:,si]*coeff)@torch.nn.functional.one_hot(di,6).double()
        if has_physics:
            prior=torch.cat((prior[:12],prior[12:].clamp_min(0)))
            parts=torch.stack((b@prior[:6],j@prior[6:12],ell@prior[12:],residual),dim=1)[n:]
        else:
            parts=None
        if self.method=="robust_geometry":
            total=parts.sum(1)
            total=torch.cat((self.robust(inputs)["residual_mm"][n:].double(),total[:,3:]),1)
            return {"total":torch.cat((total[:,:3],torch.rad2deg(total[:,3:]/reach)),1)}
        if parts is None:
            total=residual[n:]
            return {"total":torch.cat((total[:,:3],torch.rad2deg(total[:,3:]/reach)),1)}
        converted=torch.cat((parts[:,:,:3],torch.rad2deg(parts[:,:,3:]/reach)),2)
        return {"parts":converted,"total":converted.sum(1)}
