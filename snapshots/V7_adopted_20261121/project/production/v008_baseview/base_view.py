"""Base-frame source attribution over 16 counterfactuals; native B/J/L plus additive world-frame U."""
import math
import argparse, csv, hashlib, json, os, time, traceback
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--portable-root",required=True)
parser.add_argument("--shard",type=int,default=0)
parser.add_argument("--shards",type=int,default=1)
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,width=64,height=64,anti_aliasing=0,multi_gpu=False,
                       active_gpu=3,physics_gpu=3,limit_cpu_threads=5,
                       extra_args=['--/app/extensions/registryEnabled=false','--/app/enableTelemetry=false']))
import numpy as np
from scipy.spatial.transform import Rotation as R
from isaac_robot import IsaacRobot,matrix,wxyz
from native_helpers import static_state,attribution

SOURCES=("installation","joint","payload","unknown")
def four_shapley(values):
    parts=np.zeros((4,3))
    for source in range(4):
        for state in range(16):
            if state&(1<<source):continue
            k=state.bit_count()
            parts[source]+=(math.factorial(k)*math.factorial(3-k)/24)*(values[state|(1<<source)]-values[state])
    return parts

def unwrap_quat(wxyz_value):
    return R.from_quat(np.array(wxyz_value)[[1,2,3,0]]).as_matrix()
def vec(row,key,suffix,axes="xyz"):
    return np.array([float(row[f"{key}_{a}{suffix}"]) for a in axes])
def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)
def build(robot,receipt,root):
    rec=receipt["dataset"]
    fid=rec["scene_id"]
    cfg=load(root/"scenes"/(fid+".json"))
    nominal=matrix(np.asarray(cfg["nominal_base_position_scene_mm"])/1000.,unwrap_quat(cfg["nominal_base_quaternion_wxyz"]))
    actual=matrix(nominal[:3,3]+np.asarray(cfg["installation_translation_scene_mm"])/1000.,
                  R.from_euler("xyz",cfg["installation_euler_scene_deg"],degrees=True).as_matrix()@nominal[:3,:3])
    world_base=(nominal,actual)
    base_world=[np.linalg.inv(t) for t in world_base]
    axes=actual[:3,:3].T
    bias=np.deg2rad(cfg["joint_offset_deg"])
    compliance=np.array(cfg["joint_compliance_rad_per_nm"])
    masses=cfg["payload_mass_levels_kg"]
    with (root/rec["csv"]).open() as handle: rows=list(csv.DictReader(handle))
    result=dict(target_position_mm=np.empty((200,3)),target_orientation_wxyz=np.empty((200,4)),
                total_position_mean_mm=np.empty((200,5,3)),total_orientation_rotvec_deg=np.empty((200,5,3)),
                source_position_mean_mm=np.empty((200,5,4,3)),source_orientation_rotvec_deg=np.empty((200,5,4,3)),
                actual_orientation_wxyz=np.empty((200,5,4)),observation_noise_cov_mm2=np.empty((200,5,3,3)),unknown_contribution_cov_mm2=np.empty((200,5,3,3)),
                observed_total_position_mm=np.empty((len(rows),3)),row_pose_index=np.empty(len(rows),dtype=np.int16),
                row_load_index=np.empty(len(rows),dtype=np.int8),row_repeat_index=np.empty(len(rows),dtype=np.int8),
                source_order=np.array(SOURCES),payload_mass_kg=np.array(masses),physical_id=np.array(fid),
                scene_csv_sha256=np.array(rec['sha256']),schema=np.array('actual_base_16_native_counterfactual_v2'))
    last_pose=-1;max_scene_part=0.;max_actual=0.;max_pose_diff=0.;max_rotation_part=0.;n=0;done=set()
    for row_idx,row in enumerate(rows):
        pose=int(row["pose_id"][1:])-1
        mass=float(row["payload_mass_kg"]);load_idx=int(np.argmin(np.abs(np.array(masses)-mass)))
        if abs(masses[load_idx]-mass)>1e-7:raise ValueError("Unknown mass")
        result["row_pose_index"][row_idx]=pose;result["row_load_index"][row_idx]=load_idx
        result["row_repeat_index"][row_idx]=int(row["repeat_id"])-1
        observed=axes@(vec(row,"tcp_position_actual","_mm")-1000*actual[:3,3])
        ideal=nominal[:3,:3].T@(vec(row,"tcp_position_ideal","_mm")-1000*nominal[:3,3])
        result["observed_total_position_mm"][row_idx]=observed-ideal
        if (pose,load_idx) in done:continue
        done.add((pose,load_idx));n+=1
        states=[]
        q=np.deg2rad(vec(row,"joint_angle_ideal","_deg",range(1,7)))
        if load_idx==0 or pose!=last_pose:
            cached={}
        for mask in range(8):
            idx=mask&1;local_mass=mass if mask&4 else 0
            key=(mask&3,local_mass)
            if key not in cached:
                cached[key]=static_state(robot,q,bias if mask&2 else np.zeros(6),compliance,local_mass,world_base[idx])[0]
            states.append(cached[key])
        last_pose=pose
        scene_xyz=np.array([t[:3,3]*1000 for t in states])
        scene_rot=np.array([R.from_matrix(t[:3,:3]@states[0][:3,:3].T).as_rotvec(degrees=True) for t in states])
        max_actual=max(max_actual,float(np.linalg.norm(scene_xyz[7]-vec(row,"tcp_position_actual_raw","_mm"))))
        parts=attribution(scene_xyz);orientation_parts=attribution(scene_rot)
        for i,name in enumerate(SOURCES[:3]):
            max_scene_part=max(max_scene_part,float(np.max(np.abs(parts[i]-vec(row,"position_error_"+name,"_mm")))))
            max_rotation_part=max(max_rotation_part,float(np.max(np.abs(orientation_parts[i]-vec(row,"orientation_error_"+name,"_deg")))))
        base_states=[base_world[i&1]@t for i,t in enumerate(states)]
        xyz=np.array([t[:3,3]*1000 for t in base_states])
        angles=np.array([R.from_matrix(t[:3,:3]@base_states[0][:3,:3].T).as_rotvec(degrees=True) for t in base_states])
        world_mu=vec(row,"unknown_mean","_mm")
        mu=axes@world_mu
        all_xyz=np.array([xyz[mask&7]+(world_base[mask&1][:3,:3].T@world_mu if mask&8 else 0.) for mask in range(16)])
        p=four_shapley(all_xyz)
        a=four_shapley(np.array([angles[mask&7] for mask in range(16)]))
        known=attribution(xyz)
        rotation_delta=(axes-nominal[:3,:3].T)/2
        transfer=rotation_delta@world_mu
        expected=np.vstack([known[0]+transfer,known[1],known[2],mu-transfer])
        if not np.allclose(p,expected,atol=1e-8,rtol=0):raise ValueError("16-state / analytic Shapley mismatch")
        max_pose_diff=max(max_pose_diff,np.max(np.abs(ideal-xyz[0])))
        pos_mean=xyz[7]-xyz[0]+mu
        if not np.allclose(p.sum(0),pos_mean,atol=1e-8) or not np.allclose(a.sum(0),angles[7],atol=1e-8):
            raise ValueError("Base contribution closure failed")
        cov=np.array([[float(row['unknown_cov_'+v+'_mm2']) for v in axis] for axis in [('xx','xy','xz'),('xy','yy','yz'),('xz','yz','zz')]])
        result['target_position_mm'][pose]=xyz[0];result['target_orientation_wxyz'][pose]=wxyz(base_states[0][:3,:3])
        result['total_position_mean_mm'][pose,load_idx]=pos_mean;result['total_orientation_rotvec_deg'][pose,load_idx]=angles[7]
        result['source_position_mean_mm'][pose,load_idx]=p;result['source_orientation_rotvec_deg'][pose,load_idx]=a
        result['actual_orientation_wxyz'][pose,load_idx]=wxyz(base_states[7][:3,:3]);result['observation_noise_cov_mm2'][pose,load_idx]=axes@cov@axes.T
        average_axes=(axes+nominal[:3,:3].T)/2
        result['unknown_contribution_cov_mm2'][pose,load_idx]=average_axes@cov@average_axes.T
    if n!=1000 or max_scene_part>.01 or max_actual>.01 or max_pose_diff>.01 or max_rotation_part>.001:
        raise ValueError(f"Native reference mismatch {n=} {max_scene_part=} {max_actual=} {max_pose_diff=} {max_rotation_part=}")
    output=root/"base_views_v2"/(fid+".npz")
    tmp=output.with_suffix(".tmp")
    with tmp.open("wb") as handle:np.savez_compressed(handle,**result)
    os.replace(tmp,output)
    dump(output.with_suffix(".json"),dict(id=fid,source_sha256=rec["sha256"],native_conditions=n,
         artifact_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),max_world_part_mm=max_scene_part,
         max_world_rotation_part_deg=max_rotation_part,max_world_actual_mm=max_actual,max_nominal_base_delta_mm=float(max_pose_diff),
         attribution="Sixteen B/J/L/U subsets; each state's actual or nominal inverse base applied to TCP and world-frame unknown if enabled. All four Shapley parts validated against equivalent B-U interaction formula."))
    print("BASE_PUBLISHED",fid,rec["robot_model"],flush=True)

def main():
    root=Path(__file__).resolve().parents[1]
    registry=Path(__file__).with_name("registry.json")
    by_key={m["key"]:m for m in load(registry)["models"]}
    failed=set()
    key=None;robot=None
    try:
        while not (root/"STOP_BASE_VIEWS_V2").exists():
            todo=[]
            for p in (root/"receipts").glob("*.json"):
                if p.stem in failed or (root/"base_views_v2"/p.name).exists():continue
                if int(p.stem[-8:],16)%args.shards==args.shard:todo.append(load(p))
            if not todo:
                time.sleep(10)
                continue
            todo.sort(key=lambda x:(x["dataset"]["robot_model"]!=key,x["dataset"]["robot_model"],x["plan"]["instance_index"]))
            for item in todo:
                if (root/"STOP_BASE_VIEWS_V2").exists():return
                fid=item["dataset"]["scene_id"]
                try:
                    model=item["dataset"]["robot_model"]
                    if model!=key:
                        if robot is not None:robot.close();robot=None
                        key=None
                        robot=IsaacRobot(by_key[model])
                        key=model
                    build(robot,item,root)
                except Exception as error:
                    failed.add(fid);traceback.print_exc()
                    dump(root/"base_view_errors_v2"/(fid+".json"),dict(error=repr(error),traceback=traceback.format_exc()))
    finally:
        if robot is not None:robot.close()
try:main()
finally:app.close(skip_cleanup=True)
