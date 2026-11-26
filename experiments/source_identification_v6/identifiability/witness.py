"""Find displayed parameter-support witnesses on real development pose grids, never claim random seeds."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation as R

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.data.world_data import inventory,scene_ids
DATA=ROOT/"experiments/world_sources_v4/data/physical/standard"
GEN=ROOT/"production/v034_reverse_workers/generate_plan.py"
T=float(json.loads((ROOT/"experiments/fixed_tolerance_v5/threshold/locked_thresholds.json").read_bytes())["position_threshold_mm"])
DELTA=.44

def official(name,path):
    tree=ast.parse(path.read_text());f=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name)
    env={"np":np,"math":math,"R":R}
    exec(compile(ast.Module(body=[f],type_ignores=[]),str(path),"exec"),env)
    return env[name],hashlib.sha256(ast.dump(f,include_attributes=False).encode()).hexdigest()

def fieldbatch(f,ts,m):
    return np.asarray([official_field(f,t,mass)[0] for t,mass in zip(ts,m)])

def constant_copy(f,c,axis,epsilon):
    q=copy.deepcopy(f);w=np.asarray(q["mean_weights"]);w[:,axis]*=epsilon;q["mean_weights"]=w.tolist()
    q["mean_mass_weights"][axis]*=epsilon;q["mean_bias"][axis]=float(np.arctanh(c/q["mean_amplitude_mm"][axis]))
    return q

official_field,_=official("field_at",GEN)
shapley,_=official("attribution",GEN)

def try_scene(sid,cfg):
    f=cfg['unknown_field'];p=DATA/'fast_cache'/(sid+'.npz')
    target=cfg["total_error_calibration"]["scene_target_mean_norm_mm"]
    ranges=cfg["total_error_calibration"]["initial_parameter_ranges"];A=np.asarray(f["mean_amplitude_mm"]);tr=np.array(cfg["installation_translation_scene_mm"])
    # Check effective parameters against initial world-generator supports; a re-entry with gain 1 can satisfy the target.
    gain=cfg["total_error_calibration"]["parameter_gain"]
    if np.max(np.abs(cfg['installation_euler_scene_deg']))>ranges['installation_rotation_axis_halfwidth_deg']:return
    if np.max(np.abs(cfg['joint_offset_deg']))>ranges['joint_offset_axis_halfwidth_deg']:return
    low,high=ranges['unknown_mean_amplitude_mm']
    if not ((low<=A)&(A<=high)).all():return
    half=ranges['installation_translation_axis_halfwidth_mm']
    desired=gain*cfg['compliance_reference']['target_displacement_mm']
    if not ranges['reference_payload_displacement_mm'][0]<=desired<=ranges['reference_payload_displacement_mm'][1]:return
    with np.load(p,allow_pickle=False) as z:
        names=z["fields"].tolist();arr=z["values"].astype(float);M=z["mass"];P=z["pose"]
        def columns(keys):return arr[:,[names.index(k) for k in keys]]
        def pos(prefix):return columns([prefix+a+'_mm' for a in 'xyz'])
        obs=pos('position_error_total_');mu=pos('unknown_mean_');u_draw=pos('position_error_unknown_')
        actual=pos('tcp_position_actual_raw_');targetpos=pos('tcp_position_ideal_');q=columns(['tcp_quaternion_ideal_'+a for a in 'wxyz'])
        ratio=arr[:,names.index('payload_mass_kg')]/arr[:,names.index('rated_payload_kg')]
        unknown_cov=columns(['unknown_cov_'+a+'_mm2' for a in ['xx','yy','zz','xy','xz','yz']])
        if not np.allclose(obs,actual-targetpos+u_draw,atol=1e-6,rtol=0):raise ValueError('Archive mismatch')
        nox=obs.copy()
        for ax in [0,1]:
            if A[ax]<=DELTA*.5:continue
            nox[:]=obs;nox[:,ax]-=mu[:,ax]
            # Common horizontal displacement h compensates a changed field shape while keeping the mean-error calibration on target.
            bs=np.asarray([half if i!=ax else np.inf for i in range(3)])
            if (abs(tr)>bs).any():continue
            def froot(h):
                a=nox.copy();a[:,ax]+=h
                return float(np.linalg.norm(a,axis=1).mean()-target)
            hh=np.linspace(-half-tr[ax]+DELTA/2,half-tr[ax]-DELTA/2,81)
            h=next((brentq(froot,lo,hi) for lo,hi in zip(hh,hh[1:]) if froot(lo)*froot(hi)<0),None)
            if h is None:continue
            uniq=np.unique(np.column_stack([P,M]),axis=0,return_index=True,return_inverse=True)
            idx,inv=uniq[1],uniq[2]
            ts=np.broadcast_to(np.eye(4),(len(idx),4,4)).copy();ts[:,:3,:3]=R.from_quat(q[idx],scalar_first=True).as_matrix();ts[:,:3,3]=targetpos[idx]/1e3
            oldmu=fieldbatch(f,ts,ratio[idx])[inv];check=float(abs(oldmu-mu).max())
            if check>1e-7:raise ValueError("Original field differs from archive")
            left=constant_copy(f,DELTA/2,ax,0);right=constant_copy(f,-DELTA/2,ax,0)
            leftshift=np.eye(3)[ax]*(h-DELTA/2);rightshift=np.eye(3)[ax]*(h+DELTA/2)
            def outputs(l,r):
                lm=fieldbatch(l,ts,ratio[idx])[inv];rm=fieldbatch(r,ts,ratio[idx])[inv]
                leftmean=actual-targetpos+leftshift+lm;rightmean=actual-targetpos+rightshift+rm
                return lm,rm,leftmean,rightmean
            am,bm,ay,by=outputs(left,right)
            epsilon=.001
            pm,qm,py,qy=outputs(constant_copy(f,DELTA/2,ax,epsilon),constant_copy(f,-DELTA/2,ax,epsilon))
            zz=np.arange(24.).reshape(8,3);shifted=zz.copy();shifted[1::2,ax]+=DELTA
            signs=shapley(shifted)-shapley(zz)
            cv=np.asarray([official_field(left,t,m)[1]-official_field(right,t,m)[1] for t,m in zip(ts,ratio[idx])])
            epsx=u_draw-oldmu;covs=[official_field(left,t,m)[1] for t,m in zip(ts,ratio[idx])]
            noise=np.sqrt(np.min([np.min(np.linalg.eigvalsh(c)) for c in covs]))
            data={"physical_template":sid,"model":cfg["robot_model"],"scope":"Strict generator forward family using recorded native parent states and horizontal translation equivariance; constructed continuous parameter values, not two accepted RNG seeds or two new PhysX runs.",
              "axis":"XYZ"[ax],"threshold_mm":T,"required_twice_threshold_mm":2*T,"rows":len(P),"unique_pose_mass_conditions":len(ts),"distinct_poses":len(np.unique(P)),
              "template_calibration_gain":gain,"initial_range_check":True,"template_target_mm":target,"translation_world_A_mm":(tr+leftshift).tolist(),"translation_world_B_mm":(tr+rightshift).tolist(),
              "mean_amplitude_mm":A.tolist(),"original_mean_replay_max_mm":check,"unknown_axis_A_mm":DELTA/2,"unknown_axis_B_mm":-DELTA/2,
              "unknown_axis_A_bias":left["mean_bias"][ax],"unknown_axis_B_bias":right["mean_bias"][ax],"maximum_mean_total_difference_mm":float(abs(ay-by).max()),
              "maximum_shared_noise_observed_difference_mm":float(abs((ay+epsx)-(by+epsx)).max()),"maximum_covariance_difference_mm2":float(abs(cv).max()),
              "native_target_mean_recalibration_mm":[float(np.linalg.norm(x+epsx,axis=1).mean()) for x in [ay,by]],
              "min_unknown_axis_difference_mm":float(abs(am[:,ax]-bm[:,ax]).min()),"installation_axis_difference_mm":DELTA,
              "shapley_increment_rows_install_joint_load_mm":signs.tolist(),"minimum_archive_cov_principal_sd_mm":float(noise),
              "nearby_nonconstant":{"weights_multiplier":epsilon,"nonzero_centers":int(np.count_nonzero(np.asarray(f['mean_weights'])[:,ax])),
                   "min_abs_source_difference_mm":float(np.min(abs(pm[:,ax]-qm[:,ax]))),"max_abs_mean_total_difference_mm":float(abs(py-qy).max()),
                   "mean_total_relative_to_single_record_noise":float(abs(py-qy).max()/noise)}}
            assert all(abs(z-target)<1.e-6 for z in data["native_target_mean_recalibration_mm"])
            assert data["maximum_mean_total_difference_mm"]<1.e-10 and data["min_unknown_axis_difference_mm"]>2*T and np.linalg.norm(signs[1:])<1e-10
            return data

def main():
    ids=scene_ids("development");vs=Counter();form=Counter();same=Counter();mins=[];zero=Counter();picked=None
    versions={k:ROOT/"production"/v/"generate_plan.py" for k,v in {
        "strict_v1_gen034_reverse":"v034_reverse_workers","strict_v1_gen023":"v023_strict","strict_v1_gen018":"v018_strict",
        "strict_v1_anchor024":"v024_anchor","strict_v1_anchor021":"v021_anchor","strict_v1_anchor027_pool":"v027_anchor_pool"}.items()}
    for sid in sorted(ids):
        c=json.loads((DATA/"scenes"/(sid+".json")).read_bytes());v=json.loads((DATA/'receipts'/(sid+'.json')).read_bytes()).get('version')
        key=c['unknown_field'];vs[v]+=1;form[key["type"]]+=1
        with np.load(DATA/'fast_cache'/(sid+'.npz'),allow_pickle=False) as z:
            names=z['fields'].tolist();i=[names.index('unknown_mean_'+k+'_mm') for k in 'xyz'];j=[names.index('orientation_error_unknown_'+k+'_deg') for k in 'xyz']
            x=z['values'][:,i];ranges=np.ptp(x,axis=0);zero["recorded_constant_axes"]+=int(np.sum(ranges<1e-12))
            zero["nonzero_unknown_orientation_components"]+=int(np.count_nonzero(z["values"][:,j]))
            mins.append(ranges.min())
        if v in versions and v not in same:same[v]=official("field_at",versions[v])[1]
        if picked is None and v=="strict_v1_gen034_reverse":picked=try_scene(sid,c)
    if picked is None:raise ValueError("No suitable unmodified native template")
    picked.update(development_installs=len(ids),archived_versions=vs,means=zero,min_empirical_unknown_axis_range_mm=float(min(mins)),
                  file_family=form,compared_source_ast_hashes=same,strict_generator_file_sha256=hashlib.sha256(GEN.read_bytes()).hexdigest())
    (HERE/'witness.json').write_text(json.dumps(picked,indent=2))
    print(json.dumps({k:picked[k] for k in ['physical_template','model','rows','template_target_mm','native_target_mean_recalibration_mm','maximum_mean_total_difference_mm','min_unknown_axis_difference_mm','nearby_nonconstant','means']},indent=2))
if __name__=='__main__':main()
