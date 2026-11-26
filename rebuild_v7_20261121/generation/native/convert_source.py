"""Construct the audited derivative of the original Isaac native generator."""
from pathlib import Path
h=Path(__file__).resolve().parent
original=h.parents[2]/'production/v034_reverse_workers/generate_plan.py'
s=original.read_text()
def replace(a,b):
    global s
    if a not in s:raise ValueError(a)
    s=s.replace(a,b)
replace('import argparse,csv,json,hashlib,math,time,sys','import argparse,csv,json,hashlib,math,time,sys,os')
replace("'active_gpu':3,'physics_gpu':3", "'active_gpu':int(os.environ['WORLD_GPU']),'physics_gpu':int(os.environ['WORLD_GPU'])")
replace("from base_inline import BaseTargets","from world_arrays import WorldArrays")
replace("actual=matrix(nominal[:3,3]+gain*translation/1000,R.from_euler('xyz',gain*euler,degrees=True).as_matrix() @ nominal[:3,:3])","actual=matrix(nominal[:3,3]+gain*translation/1000,nominal[:3,:3])")
replace("actual=matrix(nominal[:3,3]+translation/1000,R.from_euler('xyz',euler,degrees=True).as_matrix() @ nominal[:3,:3])","actual=matrix(nominal[:3,3]+translation/1000,nominal[:3,:3])")
replace('gain*translation,gain*euler,gain*bias','gain*translation,gain*bias')
replace('translation,euler,bias','translation,bias')
replace('translation=rng.uniform(-dt,dt,3);euler=rng.uniform(-dr,dr,3);bias=np.deg2rad(rng.uniform(-dq,dq,6))',"""translation=rng.uniform(-dt,dt,3)
 # Engineering convention: axial installation twist is about the actual oriented J1 line,
 # not the world origin. Only its sum with joint zero offset enters the physical model.
 bias=np.deg2rad(rng.uniform(-dq,dq,6))
 bias[0]+=np.deg2rad(rng.uniform(-dr,dr))""")
replace(",'installation_rotation_axis_halfwidth_deg':dr",",'equivalent_first_joint_offset_axis_halfwidth_deg':dq+dr")
replace(",'installation_rotation_axis_halfwidth_deg':gain*dr",",'equivalent_first_joint_offset_axis_halfwidth_deg':gain*(dq+dr)")
replace(",'installation_euler_scene_deg':euler.tolist()","")
replace("'installation_transform_rule':'t_actual=t_nominal+delta_t_scene; R_actual=R_delta_scene@R_nominal; rotation about mounting origin'", "'installation_transform_rule':'translation only in fixed workstation world. Axial mounting twist is merged into joint_offset_deg[0]. Tilt about all other axes is excluded.'")
replace(";put(row,'installation_euler',euler,'_deg',('rx','ry','rz'))","")
replace('base_targets=BaseTargets(scene,nominal,actual,masses,repeats)','arrays=WorldArrays(qs,masses,repeats)')
begin=s.index('   cache={(3,mi)')
end=s.index('    target=states[0]', begin)
s=s[:begin]+"""   cache={(2,mi):st for mi,st in enumerate(final_states[pi])}
   for mi,mass in enumerate(masses):
    states=[]
    for mask in range(8):
     key=(mask&2,mi if mask&4 else 0)
     if key not in cache:
      cache[key]=static_state(robot,qcmd,bias if mask&2 else np.zeros(6),compliance,mass if mask&4 else 0,actual if mask&2 else nominal)
     t,qa,torque,it,res=cache[key];t=t.copy()
     # Uniform translation changes neither gravity nor orientation. Odd/even states
     # share the same realized joint configuration and are exact SE(3) translations.
     t[:3,3]+=((int(bool(mask&1))-int(bool(mask&2)))*translation/1000)
     states.append((t,qa,torque));max_residual=max(max_residual,res);max_iterations=max(max_iterations,it)
"""+s[end:]
replace('base_targets.condition(pi,mi,states,mu,cov)','arrays.condition(pi,mi,positions,angles,pc,rc,mu,cov,target,raw)')
replace('base_targets.record(rows,pi,mi,repeat,final)','arrays.record(rows,pi,mi,repeat,final)')
replace("base_targets.save(args.output/f'{scene}.npz',result['sha256'])","arrays.save(args.output/'arrays'/f'{scene}.npz',translation)")
replace("R.from_euler('xyz',cfg['installation_euler_scene_deg'],degrees=True).as_matrix()@nominal[:3,:3]","nominal[:3,:3]")
replace('from scaled import run','from world_production import run')
replace("from isaac_robot import IsaacRobot,MODELS,matrix,wxyz","from isaac_robot import IsaacRobot,matrix,wxyz")
start=s.index('MODEL_MEAN_TARGET_MM=');stop=s.index('NOISE_STD_MM',start)
s=s[:start]+'MODEL_MEAN_TARGET_MM={}\n'+s[stop:]
replace("nominal=matrix([1.2+.15*(index%3),-.4+.2*(index%2),.65],R.from_euler('z',15+11*(index%5),degrees=True).as_matrix())","nominal=np.eye(4)")
replace('from world_arrays import WorldArrays', 'from world_arrays import WorldArrays\nfrom world_datum import FLOOR_WORLD_Z_M,MINIMUM_TCP_WORLD_Z_M,MINIMUM_LINK_WORLD_Z_M')
replace('floor=t[2,3]<.03 or np.min(bodies[:,2])<.015','floor=t[2,3]<MINIMUM_TCP_WORLD_Z_M or np.min(bodies[:,2])<MINIMUM_LINK_WORLD_Z_M')
replace("'datum':'workstation','up_axis'", "'datum':'workstation nominal mounting origin and axes','floor_world_z_m':FLOOR_WORLD_Z_M,'up_axis'")
(h/'generate_world.py').write_text(s)

