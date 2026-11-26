"""Independent native tests of horizontal-shift equivariance at fixed, admissible witness values."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
GEN=ROOT/"production/v034_reverse_workers";sys.path.insert(0,str(GEN))
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"width":64,"height":64,"anti_aliasing":0,"multi_gpu":False,"active_gpu":3,"physics_gpu":3,
 "limit_cpu_threads":4,"extra_args":["--/app/asyncRendering=false","--/app/extensions/registryEnabled=false","--/app/enableTelemetry=false"]})
import math
import numpy as np
from scipy.spatial.transform import Rotation as R
from isaac_robot import IsaacRobot,matrix, wxyz
from isaacsim.core.version import get_version

def fun(name):
    p=GEN/"generate_plan.py";m=next(v for v in ast.parse(p.read_text()).body if isinstance(v,ast.FunctionDef) and v.name==name)
    env=dict(np=np,R=R,math=math);exec(compile(ast.Module(body=[m],type_ignores=[]),str(p),"exec"),env);return env[name]

def run():
    w=json.loads((HERE/"witness.json").read_bytes());sid=w["physical_template"];data=ROOT/"experiments/world_sources_v4/data/physical/standard"
    c=json.loads((data/"scenes"/(sid+".json")).read_bytes());axis="XYZ".index(w["axis"])
    robot=IsaacRobot(next(v for v in json.loads((GEN/"registry.json").read_bytes())["models"] if v["key"]==c["robot_model"]))
    nominal=matrix(np.array(c["nominal_base_position_scene_mm"])/1000,R.from_quat(np.array(c["nominal_base_quaternion_wxyz"])[[1,2,3,0]]).as_matrix())
    rot=R.from_euler('xyz',c['installation_euler_scene_deg'],degrees=True).as_matrix()@nominal[:3,:3]
    worlds=[matrix(nominal[:3,3]+np.array(w[k])/1000,rot) for k in ['translation_world_A_mm','translation_world_B_mm']]
    flds=[]
    for kv in ('unknown_axis_A_bias','unknown_axis_B_bias'):
        f=copy.deepcopy(c['unknown_field']);weights=np.array(f['mean_weights']);weights[:,axis]=0;f['mean_weights']=weights.tolist();f['mean_mass_weights'][axis]=0;f['mean_bias'][axis]=w[kv];flds.append(f)
    static=fun("static_state");mu=fun("field_at");shapley=fun("attribution")
    bias=np.deg2rad(c["joint_offset_deg"]);comp=np.array(c["joint_compliance_rad_per_nm"]);d=np.eye(3)[axis]*w["installation_axis_difference_mm"]
    n=0;cf=0;coll=0;floor=1e10;eqmax=0.;maxtotal=0.;maxrot=0.;maxshift=0.;srce=np.zeros((3,3));qmax=0.;maxcv=0.;signals=[];residuals=[]
    with np.load(data/'fast_cache'/(sid+'.npz'),allow_pickle=False) as z:
        names=z['fields'].tolist();v=z['values'];a=v[:,[names.index('joint_angle_ideal_'+str(i)+'_deg') for i in range(1,7)]]
        conds=np.unique(np.column_stack([z['pose'],z['mass']]),axis=0,return_index=True);poses,masses=conds[0].T;indices=conds[1]
        for pi,mi,ix in zip(poses,masses,indices):
            q=np.deg2rad(a[ix]);mass=float(v[ix,names.index('payload_mass_kg')]);t0=robot.read(q,nominal)[0].copy()
            xs=[];rs=[];qs=[];uf=[]
            full=int(pi)%20==0 and int(mi) in (0,2,4)
            for b,field in zip(worlds,flds):
                stack=[]
                for mask in (range(8) if full else (7,)):
                    t,qa,tq,_,eq=static(robot,q,bias if mask&2 else np.zeros(6),comp,mass if mask&4 else 0.,b if mask&1 else nominal)
                    stack.append(t.copy());eqmax=max(eqmax,float(eq))
                st=np.array(stack);p=st[-1,:3,3]*1e3;u,cv,_=mu(field,t0,mass/robot.rating)
                xs.append((p+u,shapley(st[:,:3,3]*1e3) if full else None,p));rs.append(R.from_matrix(st[-1,:3,:3]));qs.append(qa.copy());uf.append(cv)
                floor=min(floor,st[-1,2,3],robot.view.get_link_transforms()[0][:,2].min())
                if full:coll+=int(bool(robot.collision_pairs()))
            dr=float((rs[0]*rs[1].inv()).magnitude()*180/math.pi);mx=float(np.max(np.abs(xs[1][0]-xs[0][0])))
            residuals.append(mx);signals.append(float(xs[1][2][axis]-xs[0][2][axis]))
            maxtotal=max(maxtotal,mx);maxrot=max(maxrot,dr);maxshift=max(maxshift,float(np.max(abs(xs[1][2]-xs[0][2]-d))))
            qmax=max(qmax,float(abs(qs[0]-qs[1]).max()));maxcv=max(maxcv,float(abs(uf[0]-uf[1]).max()))
            if full:
                expect=np.zeros((3,3));expect[0]=d;srce=np.maximum(srce,abs(xs[1][1]-xs[0][1]-expect));cf+=1
            n+=1
    out=dict(native_version=list(get_version()),generation_program_hash=hashlib.sha256((GEN/'generate_plan.py').read_bytes()).hexdigest(),robot=c["robot_model"],installations=2,conditions_per_installation=n,distinct_commanded_poses=int(len(np.unique(poses))),full_8_coalition_conditions_per_installation=cf,
             max_observed_total_position_difference_mm=maxtotal,median_and_P95_max_axis_total_difference_mm=np.quantile(residuals,[.5,.95]).tolist(),
             min_max_installation_shift_world_axis_mm=[min(signals),max(signals)],max_shift_deviation_mm=maxshift,max_total_rotation_difference_deg=maxrot,
             max_measured_joint_state_difference_rad=qmax,max_unknown_covariance_difference_mm2=maxcv,expected_source_separation_mm=w["installation_axis_difference_mm"],
             max_native_known_source_increment_deviation_mm=srce.tolist(),worst_solver_residual_rad=eqmax,minimum_observed_height_m=float(floor),native_overlap_detections_on_subset=coll,
             note="Two explicitly assigned continuous parameter values, actual re-evaluation of both by native PhysX. Floating-point agreement reported; no independent-seed claim.")
    (HERE/"native_result.json").write_text(json.dumps(out,indent=2,allow_nan=False));print("WITNESS_NATIVE",json.dumps(out),flush=True)
    robot.close()
try:run()
finally:app.close(skip_cleanup=True)

