"""Isaac Sim headless dataset v3: full joint-limit sampling, native kinematics/dynamics."""
import argparse,csv,json,hashlib,math,time,sys
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--poses',type=int,default=200)
parser.add_argument('--scenes',type=int,default=10)
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':64,'height':64,'anti_aliasing':0})
import numpy as np
from scipy.spatial.transform import Rotation as R
from isaacsim.core.version import get_version
from isaac_robot import IsaacRobot,MODELS,matrix,wxyz

# Continuous per-scene settings. Repeat noise is deliberately small, not vendor repeatability data.
RANGES={
 'small':(.5,.02,.01,(.02,.3),(.002,.008),(.02,.3)),
 'medium':(1,.03,.02,(.05,.6),(.003,.012),(.05,.6)),
 'large':(2,.05,.03,(.1,1.2),(.005,.020),(.1,1.2))}
SOURCES=('installation','joint','payload','unknown')

def save(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n',encoding='utf-8')

def put(row,prefix,values,suffix='',axes='xyz'):
 for axis,value in zip(axes,values):row[f'{prefix}_{axis}{suffix}']=float(value)

def sample_poses(robot,rng,count,base):
 # The small uniform safety margin only avoids exporting perturbations outside hard joint limits.
 margin=np.deg2rad(.1);lo=robot.limits[:,0]+margin;hi=robot.limits[:,1]-margin
 poses=[];transforms=[];trials=0;rejected_floor=0;rejected_collision=0
 extent=np.zeros(3);minimum=np.full(3,np.inf);maximum=np.full(3,-np.inf)
 while len(poses)<count:
  trials+=1
  if trials>count*500:raise RuntimeError(f'Insufficient collision-free samples: {robot.key} {len(poses)}/{trials}')
  q=rng.uniform(lo,hi).astype(np.float32).astype(float)
  t,_=robot.read(q,base)
  local=base[:3,:3].T @ (t[:3,3]-base[:3,3]);extent=np.maximum(extent,np.abs(local))
  minimum=np.minimum(minimum,local);maximum=np.maximum(maximum,local)
  # Full installation workspace above the scene floor; no artificial above-base half-space.
  bodies=robot.view.get_link_transforms()[0]
  if t[2,3]<.03 or np.min(bodies[:,2])<.015:rejected_floor+=1;continue
  if robot.collision_pairs():rejected_collision+=1;continue
  poses.append(q);transforms.append(t)
  if len(poses)%50==0:print('SAMPLING',robot.key,len(poses),'trials',trials,flush=True)
 return np.array(poses),np.array(transforms),{
  'method':'independent_uniform_joint_limits_then_native_collision_and_floor_rejection',
  'joint_ranges_deg':np.rad2deg(np.column_stack([lo,hi])).tolist(),'joint_limit_margin_deg':.1,
  'candidate_count':trials,'rejected_floor':rejected_floor,'rejected_self_collision':rejected_collision,
  'nominal_base_candidate_tcp_bounds_mm':[list(minimum*1000),list(maximum*1000)],
  'minimum_tcp_scene_z_mm':30,'minimum_body_origin_scene_z_mm':15,
  'collision_method':'PhysX overlap_shape on authored colliders; same-body/direct-neighbor body pairs excluded',
  'sampling_note':'full six-joint allowed ranges; random reachable poses, not Cartesian-uniform or exhaustive workspace coverage',
  'candidate_max_radius_mm':float(np.max(np.linalg.norm((np.array(transforms)[:,:3,3]-base[:3,3]),axis=1))*1000)}

def make_field(robot,ideal,rng,reach):
 _,_,_,amp,sigma,_=RANGES[robot.size];n=min(32,len(ideal));chosen=rng.choice(len(ideal),n,replace=False)
 orthogonal,_=np.linalg.qr(rng.normal(size=(3,3)))
 return {'type':'smooth_pose_payload_gaussian','conditioning':'nominal TCP scene position/orientation plus mass/rated_payload',
  'center_position_scene_mm':(ideal[chosen,:3,3]*1000).tolist(),
  'center_quaternion_xyzw':R.from_matrix(ideal[chosen,:3,:3]).as_quat().tolist(),
  'position_width_mm':rng.uniform(.08,.4,n).__mul__(reach).tolist(),'orientation_width':rng.uniform(.25,.8,n).tolist(),
  'mean_weights':rng.normal(0,1.8,(n,3)).tolist(),'std_weights':rng.normal(0,1.8,(n,3)).tolist(),
  'mean_bias':rng.normal(0,.3,3).tolist(),'std_bias':rng.normal(0,.3,3).tolist(),
  'mean_mass_weights':rng.normal(0,1,3).tolist(),'std_mass_weights':rng.normal(0,1,3).tolist(),
  'mean_amplitude_mm':rng.uniform(*amp,3).tolist(),'eigen_std_bounds_mm':list(sigma),
  'covariance_eigenvectors_scene':orthogonal.tolist(),'orientation_error':'zero',
  'repeat_noise_note':'synthetic per-principal-axis Gaussian 1-sigma; not ISO repeatability or measured vendor calibration'}

def field_at(f,t,mass_ratio):
 dots=np.array(f['center_quaternion_xyzw']) @ R.from_matrix(t[:3,:3]).as_quat()
 dist=np.sum((np.array(f['center_position_scene_mm'])-t[:3,3]*1000)**2,axis=1)
 b=np.exp(-.5*dist/np.array(f['position_width_mm'])**2-.5*(1-dots**2)/np.array(f['orientation_width'])**2)
 mu=np.array(f['mean_amplitude_mm'])*np.tanh(b @ np.array(f['mean_weights'])/(b.sum()+.15)+f['mean_bias']+mass_ratio*np.array(f['mean_mass_weights']))
 s=b @ np.array(f['std_weights'])/(b.sum()+.15)+f['std_bias']+mass_ratio*np.array(f['std_mass_weights'])
 low,high=f['eigen_std_bounds_mm'];std=low+(high-low)/(1+np.exp(-s));e=np.array(f['covariance_eigenvectors_scene'])
 l=e @ np.diag(std);return mu,l @ l.T,l

def attribution(values):
 out=np.zeros((3,3))
 for i in range(3):
  for mask in range(8):
   if mask & (1<<i):continue
   n=mask.bit_count();out[i]+=math.factorial(n)*math.factorial(2-n)/6*(values[mask | (1<<i)]-values[mask])
 return out

def static_state(robot,command,bias,compliance,mass,base):
 target=command+bias;q=target.copy();previous_quantized=None
 for iteration in range(40):
  t,actual=robot.read(q,base);torque=robot.payload_torque(mass)
  next_q=target+compliance*torque;residual=float(np.max(np.abs(actual-next_q)))
  if mass==0 or residual<3e-7 or np.max(np.abs(next_q-q))<2e-10 or (previous_quantized is not None and np.array_equal(actual,previous_quantized)):
   if residual>4e-7:raise RuntimeError(f'Equilibrium residual {residual}')
   return t,actual,torque,iteration+1,residual
  if np.any(next_q<robot.limits[:,0]) or np.any(next_q>robot.limits[:,1]):raise RuntimeError('Perturbation exceeds hard joint limits')
  previous_quantized=actual.copy();q=next_q
 raise RuntimeError('Static compliance iteration failed')

def calibrate_compliance(robot,poses,base,bias,rng):
 shape=np.exp(rng.uniform(-.7,.7,6));mass=robot.rating*.25;candidates=[]
 for q in poses[:min(32,len(poses))]:
  robot.read(q+bias,base);torque=robot.payload_torque(mass)
  j=robot.jacobian(robot.last_to_tcp[:3,3]);sensitivity=np.linalg.norm(j @ (shape*torque))
  candidates.append((sensitivity,q.copy()))
 sensitivity,ref=max(candidates,key=lambda x:x[0])
 if sensitivity<1e-8:raise RuntimeError('No nondegenerate compliance reference')
 desired=float(rng.uniform(*RANGES[robot.size][-1]));c=shape*desired/1000/sensitivity
 before,_=robot.read(ref+bias,base);after,_,_,_,_=static_state(robot,ref,bias,c,mass,base)
 return c,{'pose_deg':np.rad2deg(ref).tolist(),'mass_kg':mass,'target_displacement_mm':desired,
           'native_readback_displacement_mm':float(np.linalg.norm(after[:3,3]-before[:3,3])*1000)}

def check_native(robot,poses,base):
 q=poses[0];robot.read(q,base);j=robot.jacobian();g=robot.payload_torque(robot.rating*.25)
 reference=j.T @ np.array([0,0,-9.81*robot.rating*.25]);torque_error=float(np.max(np.abs(g-reference)))
 eps=.001;numerical=[]
 for i in range(6):
  qp=q.copy();qm=q.copy();qp[i]+=eps;qm[i]-=eps
  tp,_=robot.read(qp,base);tm,_=robot.read(qm,base)
  pp=tp[:3,3]+tp[:3,:3] @ [0,0,.05];pm=tm[:3,3]+tm[:3,:3] @ [0,0,.05]
  numerical.append((pp-pm)/(2*eps))
 jac_error=float(np.max(np.abs(j-np.array(numerical).T)))
 if torque_error>max(.01,float(np.max(np.abs(reference)))*1e-4) or jac_error>.003:
  raise RuntimeError(f'Native gravity/Jacobian mismatch {robot.key}: {torque_error}, {jac_error}')
 return {'native_gravity_vs_native_jacobian_max_nm':torque_error,'native_jacobian_vs_finite_difference_m_per_rad':jac_error}

def run_scene(robot,index):
 started=time.time();scene=f'scene_{index:03d}_{robot.key}';seed=2026111000+index
 rng=np.random.default_rng(seed);noise_rng=np.random.default_rng(seed+100000);repeat_rng=np.random.default_rng(seed+200000)
 nominal=matrix([1.2+.15*(index%3),-.4+.2*(index%2),.65],R.from_euler('z',15+11*(index%5),degrees=True).as_matrix())
 metadata=robot.metadata();qs,ideal,screening=sample_poses(robot,rng,args.poses,nominal)
 repeats=repeat_rng.integers(1,4,args.poses);reach=metadata['reach_reference_mm']
 dt,dr,dq,_,_,_=RANGES[robot.size];translation=rng.uniform(-dt,dt,3);euler=rng.uniform(-dr,dr,3);bias=np.deg2rad(rng.uniform(-dq,dq,6))
 actual=matrix(nominal[:3,3]+translation/1000,R.from_euler('xyz',euler,degrees=True).as_matrix() @ nominal[:3,:3])
 native_checks=check_native(robot,qs,actual);compliance,reference=calibrate_compliance(robot,qs,actual,bias,rng)
 field=make_field(robot,ideal,rng,reach);masses=metadata['payload_mass_levels_kg']
 cfg={'scene_id':scene,'robot_model':robot.key,'seed':seed,'noise_seed':seed+100000,'repeat_seed':seed+200000,
  'rows':int(len(masses)*sum(repeats)),'unique_poses':args.poses,'repeat_counts_per_pose':repeats.tolist(),
  'repeat_rule':'one discrete uniform draw from {1,2,3} per target pose; same count for all 5 mass conditions',
  'nominal_base_position_scene_mm':(nominal[:3,3]*1000).tolist(),'nominal_base_quaternion_wxyz':wxyz(nominal[:3,:3]).tolist(),
  'installation_translation_scene_mm':translation.tolist(),'installation_euler_scene_deg':euler.tolist(),
  'installation_transform_rule':'t_actual=t_nominal+delta_t_scene; R_actual=R_delta_scene@R_nominal; rotation about mounting origin',
  'joint_offset_deg':np.rad2deg(bias).tolist(),'joint_compliance_rad_per_nm':compliance.tolist(),
  'compliance_reference':reference,'payload_mass_levels_kg':masses,'payload_com_flange_mm':[0,0,50],
  'self_weight_and_tool':'assumed compensated; unloaded-minus-loaded compensation torque removes baseline mass contribution',
  'payload_body':'dedicated fixed body dataset_payload at flange (0,0,50) mm; only its mass changes; robot link COMs remain untouched',
  'payload_response_method':'native_PhysX_gravity_difference_plus_synthetic_joint_compliance',
  'unknown_field':field,'pose_sampling':screening,'native_api_checks':native_checks,
  'scene_frame':{'datum':'workstation','up_axis':'Z','gravity_m_s2':[0,0,-9.81]},'isaac_sim_version':list(get_version()),
  'label_rule':'known-source Shapley over 8 counterfactuals; additive unknown TCP position draw',
  'physx_dof_names':robot.names,'auxiliary_joint_positions_rad':{n:float(robot.qinitial[0,i]) for i,n in enumerate(robot.names) if i not in robot.ids}}
 file=args.output/'data'/f'{scene}.csv';max_residual=0.;max_iterations=0;rows=0
 with file.open('w',encoding='ascii',newline='') as stream:
  writer=None
  for pi,qcmd in enumerate(qs):
   cache={}
   for mi,mass in enumerate(masses):
    states=[]
    for mask in range(8):
     key=(mask&3,mi if mask&4 else 0)
     if key not in cache:
      cache[key]=static_state(robot,qcmd,bias if mask&2 else np.zeros(6),compliance,mass if mask&4 else 0,actual if mask&1 else nominal)
     t,qa,torque,it,res=cache[key];states.append((t,qa,torque));max_residual=max(max_residual,res);max_iterations=max(max_iterations,it)
    target=states[0][0];raw,qa,torque=states[7]
    positions=np.array([s[0][:3,3]*1000 for s in states]);angles=np.array([R.from_matrix(s[0][:3,:3] @ target[:3,:3].T).as_rotvec(degrees=True) for s in states])
    pc=attribution(positions);rc=attribution(angles);mu,cov,l=field_at(field,target,mass/robot.rating)
    for repeat in range(1,int(repeats[pi])+1):
     noise=mu+l @ noise_rng.normal(size=3);final=positions[7]+noise;total=final-positions[0]
     row={'sample_id':f'{scene}_p{pi+1:03d}_m{mi}_r{repeat}','scene_id':scene,'robot_model':robot.key,'pose_id':f'p{pi+1:03d}',
      'repeat_id':repeat,'repeat_count':int(repeats[pi]),'payload_mass_kg':mass,'rated_payload_kg':robot.rating,'reach_reference_mm':reach}
     put(row,'payload_com',[0,0,50],'_mm');put(row,'joint_origin_distance',metadata['joint_origin_distances_mm'],'_mm',range(1,7))
     put(row,'joint_angle_ideal',np.rad2deg(qcmd),'_deg',range(1,7));put(row,'joint_angle_actual',np.rad2deg(qa),'_deg',range(1,7))
     put(row,'joint_offset',np.rad2deg(bias),'_deg',range(1,7));put(row,'joint_payload_deflection',np.rad2deg(qa-qcmd-bias),'_deg',range(1,7))
     put(row,'payload_joint_torque',torque,'_nm',range(1,7));put(row,'installation_translation',translation,'_mm');put(row,'installation_euler',euler,'_deg',('rx','ry','rz'))
     put(row,'tcp_position_ideal',positions[0],'_mm');put(row,'tcp_position_actual_raw',positions[7],'_mm');put(row,'tcp_position_actual',final,'_mm')
     for state,t in [('ideal',target),('actual',raw)]:
      put(row,'tcp_euler_'+state,R.from_matrix(t[:3,:3]).as_euler('xyz',degrees=True),'_deg',('rx','ry','rz'));put(row,'tcp_quaternion_'+state,wxyz(t[:3,:3]),axes=('w','x','y','z'))
     put(row,'position_error_total',total,'_mm');row['position_error_total_norm_mm']=float(np.linalg.norm(total))
     put(row,'orientation_error_total',angles[7],'_deg');row['orientation_error_total_norm_deg']=float(np.linalg.norm(angles[7]))
     for i,source in enumerate(SOURCES):
      put(row,'position_error_'+source,pc[i] if i<3 else noise,'_mm');put(row,'orientation_error_'+source,rc[i] if i<3 else np.zeros(3),'_deg')
     put(row,'unknown_mean',mu,'_mm')
     for name,(i,j) in zip(('xx','yy','zz','xy','xz','yz'),((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):row[f'unknown_cov_{name}_mm2']=float(cov[i,j])
     row['unknown_std_rms_mm']=float(np.sqrt(np.trace(cov)/3))
     if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
     writer.writerow({k:format(v,'.12g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()});rows+=1
   if (pi+1)%50==0:print('GENERATING',scene,pi+1,'poses',rows,'rows',round(time.time()-started,1),'seconds',flush=True)
 cfg.update(data_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),native_api_calls=robot.native_calls.copy(),
            maximum_equilibrium_residual_rad=max_residual,maximum_solver_iterations=max_iterations)
 save(args.output/'scenes'/f'{scene}.json',cfg)
 result={'scene_id':scene,'robot_model':robot.key,'csv':f'data/{file.name}','rows':rows,'columns':len(row),'bytes':file.stat().st_size,
         'repeat_histogram':{str(n):int(sum(repeats==n)) for n in (1,2,3)},'sha256':cfg['data_sha256']}
 print('SCENE_DONE',scene,rows,flush=True);return result,metadata

def main():
 for part in ('data','scenes'):(args.output/part).mkdir(parents=True,exist_ok=True)
 results=[];models={}
 for i,model_index in enumerate((list(range(8))+[0,6])[:args.scenes],1):
  robot=IsaacRobot(MODELS[model_index])
  try:result,model=run_scene(robot,i)
  finally:robot.close()
  results.append(result);models[model['robot_model']]=model
  save(args.output/'robot_models.json',models)
  save(args.output/'generation_summary.json',{'generated_date':'2026-11-10','version':'v3','isaac_sim_version':list(get_version()),
   'coordinate_frame':'scene','scene_count':len(results),'model_count':len(models),'total_rows':sum(x['rows'] for x in results),
   'poses_per_scene':args.poses,'mass_conditions_per_pose':5,'repeat_range':[1,3],'datasets':results,
   'native_apis':['get_dof_limits','set_dof_positions','set_root_transforms','update_articulations_kinematic','get_link_transforms',
                 'get_jacobians','UsdPhysics.FixedJoint','UsdPhysics.MassAPI','set_masses','get_gravity_compensation_forces','overlap_shape'],
   'custom_parts':['scene/pose RNG orchestration','Gaussian field','synthetic compliance and scalar equilibrium iteration','source attribution and CSV export'],
   'sampling':'full joint limits with 0.1 degree margin, native authored-collider rejection; not Cartesian-uniform',
   'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'native_adapter_sha256':hashlib.sha256(Path(__file__).with_name('isaac_robot.py').read_bytes()).hexdigest()})
 print('GENERATION_COMPLETE',sum(x['rows'] for x in results),flush=True)

try:main()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush()
finally:app.close(skip_cleanup=True)
