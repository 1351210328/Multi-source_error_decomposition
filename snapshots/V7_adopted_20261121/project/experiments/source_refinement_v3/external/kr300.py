"""Nominal KR300 table 1 of Selingue et al. (2023), no identified constants."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/"experiments/full_coverage_v2"
RELEASE=next((SRC/"evaluation/portable_release_v1/releases").glob("v*/predict.py")).parent
QCOL=[f"Theta_{i} (rad)" for i in range(1,7)]
XYZ=["X (mm)","Y (mm)","Z (mm)"]
A=np.array([0,350,1150,-41,0,0.])
ALPHA=np.array([0,-90,0,-90,90,-90.])
D=np.array([675,0,0,1000,0,240.])
BIAS=np.array([0,0,-90,0,0,180.])
SIGN=np.array([-1,1,1,-1,1,-1.])
TOOL=np.array([164.391,-43.986,48.695])
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def calc(q):
    """Vectorized Tx(a) Rx(alpha) Rz(s*q + offset) Tz(d), then author tool."""
    n=len(q);T=np.broadcast_to(np.eye(4),(n,4,4)).copy()
    for i in range(6):
        c=np.cos(q[:,i]*SIGN[i]+np.deg2rad(BIAS[i]))
        s=np.sin(q[:,i]*SIGN[i]+np.deg2rad(BIAS[i]))
        ca,sa=np.cos(np.deg2rad(ALPHA[i])),np.sin(np.deg2rad(ALPHA[i]))
        M=np.zeros((n,4,4));M[:,0,0]=c;M[:,0,1]=-s;M[:,0,3]=A[i]
        M[:,1,0]=s*ca;M[:,1,1]=c*ca;M[:,1,2]=-sa;M[:,1,3]=-sa*D[i]
        M[:,2,0]=s*sa;M[:,2,1]=c*sa;M[:,2,2]=ca;M[:,2,3]=ca*D[i];M[:,3,3]=1
        T=T@M
    U=T.copy();U[:,:3,3]+=T[:,:3,:3]@TOOL
    return T,U
def block(val=None):return {"value":val,"observed_mask":int(val is not None)}
def poses(ts):
    q=Rotation.from_matrix(ts[:,:3,:3]).as_quat(scalar_first=True)
    return [{"position_mm":p.tolist(),"orientation_wxyz":r.tolist()} for p,r in zip(ts[:,:3,3],q)]
@lru_cache
def scene():
    frames=[];origins=[];axes=[];home=np.eye(4)
    for i in range(6):
        rx=Rotation.from_rotvec([np.deg2rad(ALPHA[i]),0,0]).as_matrix()
        p=np.eye(4);p[:3,:3]=rx@Rotation.from_euler("z",BIAS[i],degrees=True).as_matrix()
        p[:3,3]=(np.array([A[i],0,0])+rx@np.array([0,0,D[i]]))/1000
        home=home@p;axis=[0,0,float(SIGN[i])]
        origins.append((1000*home[:3,3]).tolist());axes.append((home[:3,:3]@axis).tolist())
        frames.append({"name":f"A{i+1}","parent_body":f"link_{i}","child_body":f"link_{i+1}",
                       "axis_in_joint_frame":axis,"parent_to_joint_matrix_m":p.tolist(),
                       "child_to_joint_matrix_m":np.eye(4).tolist()})
    tip=np.eye(4);tip[:3,3]=TOOL/1000
    zero=poses(calc(np.zeros((1,6)))[1])[0]
    mech={"robot_model":"KUKA_KR300_author_MDH","arm_joint_names":[f"A{i+1}" for i in range(6)],
          "joint_frames":frames,"joint_axes_at_zero":axes,"joint_origins_at_zero_mm":origins,
          "root_body_to_base_matrix_m":np.eye(4).tolist(),"last_body_to_tcp_matrix_m":tip.tolist(),
          "nominal_tcp_at_zero_position_mm":zero["position_mm"],"nominal_tcp_at_zero_wxyz":zero["orientation_wxyz"],
          "tcp_definition":"author flange to laser tracker SMR","reach_reference_mm":float(np.linalg.norm(calc(np.zeros((1,6)))[0][0,:3,3])),
          "rated_payload_kg":300.}
    datum={"output_frame":"actual_base","units":{"position":"mm","angle":"deg","compliance":"rad/(N*m)","structure_matrix_translation":"m"},
          "scene_frame":{"datum":"published robot base","up_axis":"Z","gravity_m_s2":[0.,0.,-9.81]},
          "nominal_base_position_mm":[0.,0.,0.],"nominal_base_orientation_wxyz":[1.,0.,0.,0.]}
    return {"robot_nominal":mech,"coordinate_system":datum,"fixed_auxiliary_joint_positions_rad":{},
            **{k:block() for k in ("installation_translation_mm","installation_rotation_wxyz","joint_offset_deg","joint_compliance_rad_per_nm")}}
def stable(*parts):
    return hashlib.sha256("|".join(map(str,parts)).encode()).hexdigest()
@lru_cache
def data():
    src=[]
    for w in (1,2):
        tab=pd.read_csv(HERE/"raw"/f"subworkspace_{w}.csv")
        assert list(tab.columns)==["Index",*QCOL,"Payload (kg)",*XYZ] and len(tab)==3300
        tab["workspace"]=w;src.append(tab)
    df=pd.concat(src,ignore_index=True)
    q=df[QCOL].to_numpy();mass=df["Payload (kg)"].to_numpy();ws=df["workspace"].to_numpy()
    assert np.isfinite(df.to_numpy()).all()
    features=np.column_stack((np.sin(q),np.cos(q)))
    parent=np.arange(len(q))
    def leader(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in sorted(cKDTree(features).query_pairs(r=1.e-5)):
        x,y=leader(i),leader(j);parent[max(x,y)]=min(x,y)
    labels=np.array([leader(i) for i in range(len(q))]);unique=np.unique(labels)
    part={}
    for w in (1,2):
        groups=sorted(set(labels[ws==w]),key=lambda g:stable("kr300-groups-v1",g))
        for k,g in enumerate(groups):
            assert g not in part
            part[g]="technical" if k<16 else ("support" if k<int(len(groups)*.30) else "query")
    record_role=np.array([part[g] for g in labels])
    flange,tcp=calc(q)
    return dict(df=df,q=q,ws=ws,mass=mass,group=labels,roles=record_role,
                nominal=tcp[:,:3,3],observed=df[XYZ].to_numpy(),flange=poses(flange),target=poses(tcp))
def task(db,support,query,mask_mass):
    loads=sorted(set(db["mass"]));names={m:"payload_group_"+stable("blind",m)[:10] for m in loads}
    known=lambda m:not mask_mass
    groups={names[m]:{"mass_kg":block(float(m) if known(m) else None),"com_flange_mm":block()} for m in loads}
    def row(i,support):
        x={"command_joint_deg":np.rad2deg(db["q"][i]).tolist(),"target_pose":db["target"][i],"nominal_flange_pose":db["flange"][i],
           "load_group":names[db["mass"][i]]}
        if support:
            x["total_position_error_mm"]=(db["observed"][i]-db["nominal"][i]).tolist();x["measurement_method"]=block("laser_tracker")
            for field in ("actual_orientation_wxyz","joint_feedback_deg","measurement_precision_mm","data_quality","repeat_index","batch_token"):
                x[field]=block()
        return x
    return {"scene":scene(),"load_groups":groups,"support":[row(i,True) for i in support],"query":[row(i,False) for i in query]}
if __name__=="__main__":
    db=data();ws,m,g,role=(db[n] for n in ("ws","mass","group","roles"))
    stat={}
    for w in (1,2):
        mask=ws==w;stat[str(w)]={"masses":{},"technical_base_alignment":{},"triple_q_groups":{}}
        for a in np.unique(m[mask]):
            stat[str(w)]["masses"][str(a)]={k:int(np.sum(mask&(role==k)&(m==a))) for k in ["technical","support","query"]}
        for k in ("technical","support","query"):
            sets=[set(g[mask&(role==k)&(m==a)]) for a in np.unique(m[mask])]
            stat[str(w)]["triple_q_groups"][k]=len(set.intersection(*sets))
        ids=mask&(role=="technical")
        y=db["observed"][ids]-db["nominal"][ids]
        stat[str(w)]["technical_base_alignment"]={"n":int(ids.sum()),"mean_xyz_mm":y.mean(0).tolist(),"median_vector_norm_mm":float(np.median(np.linalg.norm(y,axis=1)))}
    print(json.dumps(stat,indent=2))
    out=HERE/"field_audit.json"
    if out.exists():assert json.loads(out.read_bytes())==stat
    else:out.write_text(json.dumps(stat,indent=2)+"\n")

