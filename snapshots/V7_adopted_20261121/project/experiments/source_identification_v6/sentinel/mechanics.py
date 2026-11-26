"""Full observed mechanism replay. Uses only the same scene/command/load data seen by a public predictor."""
import numpy as np
from scipy.spatial.transform import Rotation


def val(block):
    mask = block["observed_mask"]
    if not np.all(mask) or block["value"] is None:
        raise ValueError("Full mechanical observation required by this diagnostic")
    return np.asarray(block["value"],dtype=float)


def rotate(R, v):
    return np.einsum("...ij,...j->...i",R,v,optimize=False)


def axis_turn(axis,angles):
    return Rotation.from_rotvec((axis*angles[...,None]).reshape(-1,3)).as_matrix().reshape((*angles.shape,3,3))


def rotq(wxyz):
    return Rotation.from_quat(wxyz,scalar_first=True).as_matrix()


def predict(public):
    scene=public["scene"]
    coords=scene["coordinate_system"];robot=scene["robot_nominal"]
    if coords["output_frame"]!="scene" or coords["scene_frame"]["datum"]!="workstation":
        raise ValueError("World mechanical data expected")
    q=np.deg2rad(np.array([r["command_joint_deg"] for r in public["query"]]))
    target=np.array([r["target_pose"]["position_mm"] for r in public["query"]])*.001
    orient=rotq(np.array([r["target_pose"]["orientation_wxyz"] for r in public["query"]]))
    groups=public["load_groups"]
    mass=np.array([float(val(groups[r["load_group"]]["mass_kg"])) for r in public["query"]])
    com=.001*np.array([val(groups[r["load_group"]]["com_flange_mm"]) for r in public["query"]])
    gm=np.array(coords["scene_frame"]["gravity_m_s2"])
    base=np.asarray(coords["nominal_base_position_mm"])*.001
    R0=rotq(coords["nominal_base_orientation_wxyz"])
    install=rotq(val(scene["installation_rotation_wxyz"]))
    trans=val(scene["installation_translation_mm"])*.001
    bias=np.deg2rad(val(scene["joint_offset_deg"]))
    compliance=val(scene["joint_compliance_rad_per_nm"])
    a0=np.array(robot["joint_axes_at_zero"]);a0/=np.linalg.norm(a0,axis=-1,keepdims=True)
    o0=np.array(robot["joint_origins_at_zero_mm"])*.001
    n=len(q); identities=np.broadcast_to(np.eye(3),(n,3,3))
    rr=R0;tt=base
    axes=[]; origins=[]
    for j in range(6):
        a=a0[j];o=o0[j]
        axes.append(rotate(rr,a));origins.append(tt+rotate(rr,o))
        s=axis_turn(a,q[:,j]);tt=tt+rotate(rr,o-rotate(s,o));rr=rr@s
    axes=np.stack([np.broadcast_to(a,(n,3)) for a in axes],axis=1)
    origins=np.stack([np.broadcast_to(o,(n,3)) for o in origins],axis=1)
    def state(which,angle,need_torque):
        rb=install if which&1 else np.eye(3)
        rr=rb;tt=base+trans-rotate(rb,base) if which&1 else np.zeros(3)
        aa=[];oo=[]
        for j in range(6):
            a=axes[:,j];o=origins[:,j]
            if need_torque:
                aa.append(rotate(rr,a));oo.append(tt+rotate(rr,o))
            s=axis_turn(a,angle[:,j]);tt=tt+rotate(rr,o-rotate(s,o));rr=rr@s
        dp=1000*(rotate(rr-identities,target)+tt)
        rv=Rotation.from_matrix(rr).as_rotvec(degrees=True)
        if not need_torque:
            return np.c_[dp,rv], None
        aa=np.stack(aa,1);oo=np.stack(oo,1)
        com_p=rotate(rr,target+rotate(orient,com))+tt
        tau=mass[:,None]*np.einsum("nkj,j->nk",np.cross(aa,com_p[:,None]-oo),gm)
        return np.c_[dp,rv], tau
    states=[]
    equilibrium_error=0
    for switch in range(8):
        initial=np.broadcast_to(bias if switch&2 else np.zeros(6),(n,6))
        angle=initial
        if switch&4:
            for iteration in range(40):
                _,torque=state(switch,angle,True)
                nxt=initial+compliance*torque
                residual=np.max(np.abs(nxt-angle))
                angle=nxt
                if residual<2e-12:
                    break
            else:
                raise ArithmeticError("Static equilibrium did not converge")
            equilibrium_error=max(equilibrium_error,float(residual))
        now,_=state(switch,angle,False)
        states.append(now)
    parts=[]
    for j in range(3):
        terms=[(states[s|(1<<j)]-states[s])*(1/6 if s.bit_count()==1 else 1/3) for s in range(8) if not s&(1<<j)]
        parts.append(sum(terms))
    return np.stack(parts,1),states[1],equilibrium_error
