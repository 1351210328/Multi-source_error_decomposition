"""Isaac Sim headless dataset v4: scene-level error magnitudes, small repeat noise."""
import argparse,csv,json,hashlib,math,time,sys
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--poses',type=int,default=200)
parser.add_argument('--scenes',type=int,default=10)
parser.add_argument('--portable-root', type=Path, required=True)
parser.add_argument('--plan',type=Path,required=True)
parser.add_argument('--canary',default=None)
parser.add_argument('--shard',type=int,required=True)
parser.add_argument('--shards',type=int,required=True)
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':64,'height':64,'anti_aliasing':0,'multi_gpu':False,'active_gpu':3,'physics_gpu':3,'limit_cpu_threads':5,'extra_args':['--/app/asyncRendering=false','--/exts/omni.kit.registry.nucleus/registries/0/enabled=false','--/app/extensions/registryEnabled=false','--/app/enableTelemetry=false']})
import numpy as np
from scipy.spatial.transform import Rotation as R
from isaacsim.core.version import get_version
from isaac_robot import IsaacRobot,MODELS,matrix,wxyz
from base_inline import BaseTargets

# Synthetic mean-error targets; these are not manufacturer accuracy specifications.
MODEL_MEAN_TARGET_MM={'ur5':2.,'fanuc_crx10ia':3.,'denso_cobotta_pro1300':3.5,'ur20':4.,
 'fanuc_m710ic50':6.,'kawasaki_rs080n':6.5,'fanuc_m900ib280':7.,'kuka_kr210_l150':7.5}
NOISE_STD_MM={'small':(.002,.008),'medium':(.003,.012),'large':(.005,.020)}
TARGET_RELATIVE_TOLERANCE=.01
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
  if trials>max(count*120,500):raise RuntimeError(f'Insufficient collision-free samples: {robot.key} {len(poses)}/{trials}')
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
  'collision_method':'Intrinsic PhysX-cooked convex geometry in native rigid-link frames; FCL GJK narrowphase with same-body and direct-neighbor exclusions',
  'sampling_note':'full six-joint allowed ranges; random reachable poses, not Cartesian-uniform or exhaustive workspace coverage',
  'candidate_max_radius_mm':float(np.max(np.linalg.norm((np.array(transforms)[:,:3,3]-base[:3,3]),axis=1))*1000)}

def make_field(robot,ideal,rng,reach,mean_scale):
 sigma=NOISE_STD_MM[robot.size];n=min(32,len(ideal));chosen=rng.choice(len(ideal),n,replace=False)
 orthogonal,_=np.linalg.qr(rng.normal(size=(3,3)))
 return {'type':'smooth_pose_payload_gaussian','conditioning':'nominal TCP scene position/orientation plus mass/rated_payload',
  'center_position_scene_mm':(ideal[chosen,:3,3]*1000).tolist(),
  'center_quaternion_xyzw':R.from_matrix(ideal[chosen,:3,:3]).as_quat().tolist(),
  'position_width_mm':rng.uniform(.08,.4,n).__mul__(reach).tolist(),'orientation_width':rng.uniform(.25,.8,n).tolist(),
  'mean_weights':rng.normal(0,1.8,(n,3)).tolist(),'std_weights':rng.normal(0,1.8,(n,3)).tolist(),
  'mean_bias':rng.normal(0,.3,3).tolist(),'std_bias':rng.normal(0,.3,3).tolist(),
  'mean_mass_weights':rng.normal(0,1,3).tolist(),'std_mass_weights':rng.normal(0,1,3).tolist(),
  'mean_amplitude_mm':rng.uniform(.08,.35,3).__mul__(mean_scale).tolist(),'eigen_std_bounds_mm':list(sigma),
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
 if np.any(q<robot.limits[:,0]) or np.any(q>robot.limits[:,1]):raise RuntimeError('Fixed offset exceeds hard joint limits')
 for iteration in range(40):
  t,actual=robot.read(q,base);torque=robot.payload_torque(mass)
  next_q=target+compliance*torque;residual=float(np.max(np.abs(actual-next_q)))
  if mass==0 or residual<3e-7 or np.max(np.abs(next_q-q))<2e-10 or (previous_quantized is not None and np.array_equal(actual,previous_quantized)):
   if residual>4e-7:raise RuntimeError(f'Equilibrium residual {residual}')
   return t,actual,torque,iteration+1,residual
  if np.any(next_q<robot.limits[:,0]) or np.any(next_q>robot.limits[:,1]):raise RuntimeError('Perturbation exceeds hard joint limits')
  previous_quantized=actual.copy();q=next_q
 raise RuntimeError('Static compliance iteration failed')

def calibrate_compliance(robot,poses,base,bias,rng,mean_scale):
 shape=np.exp(rng.uniform(-.7,.7,6));mass=robot.rating*.25;candidates=[]
 for q in poses[:min(32,len(poses))]:
  robot.read(q+bias,base);torque=robot.payload_torque(mass)
  j=robot.jacobian(robot.last_to_tcp[:3,3]);sensitivity=np.linalg.norm(j @ (shape*torque))
  candidates.append((sensitivity,q.copy()))
 sensitivity,ref=max(candidates,key=lambda x:x[0])
 if sensitivity<1e-8:raise RuntimeError('No nondegenerate compliance reference')
 desired=float(rng.uniform(.08,.30)*mean_scale);c=shape*desired/1000/sensitivity
 before,_=robot.read(ref+bias,base);after,_,_,_,_=static_state(robot,ref,bias,c,mass,base)
 return c,{'pose_deg':np.rad2deg(ref).tolist(),'mass_kg':mass,'target_displacement_mm':desired,
           'native_readback_displacement_mm':float(np.linalg.norm(after[:3,3]-before[:3,3])*1000)}

def calibrate_total_error(robot,qs,ideal,nominal,translation,euler,bias,compliance,field,masses,repeats,target,rng,noise_seed):
 # Scale only fixed systematic parameters, then recompute native states. Never scale exported positions or noise.
 initial_mu=np.array([[field_at(field,t,m/robot.rating)[0] for m in masses] for t in ideal])
 draws_rng=np.random.default_rng(noise_seed)
 draws=[[draws_rng.normal(size=(int(repeat),3)) for mass in masses] for repeat in repeats]
 gain=1.;history=[];replacements=[]
 for attempt in range(12):
  actual=matrix(nominal[:3,3]+gain*translation/1000,R.from_euler('xyz',gain*euler,degrees=True).as_matrix() @ nominal[:3,:3])
  norms=[];states=[]
  for pi,q in enumerate(qs):
   # Reject inadmissible nominal configurations after applying known errors. Keep parameters, seeds and repeat weights fixed.
   for trial in range(200):
    try:
     current=[static_state(robot,q,gain*bias,gain*compliance,m,actual) for m in masses]
     # Only a near-limit pose can encounter a source-off violation under bounded sub-degree perturbations.
     if np.min(np.minimum(q-robot.limits[:,0],robot.limits[:,1]-q))<np.deg2rad(5):
      for flags in (0,1,2):
       state_base=actual if flags&1 else nominal
       state_bias=gain*bias if flags&2 else np.zeros(6)
       for m in masses:static_state(robot,q,state_bias,gain*compliance,m,state_base)
     break
    except RuntimeError as error:
     if 'hard joint limits' not in str(error):raise
     old=q.copy();new_q,new_t,stats=sample_poses(robot,rng,1,nominal)
     qs[pi]=new_q[0];q=qs[pi];ideal[pi]=new_t[0]
     initial_mu[pi]=[field_at(field,ideal[pi],m/robot.rating)[0] for m in masses]
     replacements.append({'pose_id':f'p{pi+1:03d}','old_command_deg':np.rad2deg(old).tolist(),'new_command_deg':np.rad2deg(q).tolist(),'rejected_conditions':[str(error)],'replacement_sampling':stats})
   else:raise RuntimeError('No replacement pose satisfied perturbed joint limits')
   states.append(current)
   errors=np.array([s[0][:3,3]*1000 for s in current])-ideal[pi,:3,3]*1000+gain*initial_mu[pi]
   norms.append(np.linalg.norm(errors,axis=1))
  norms=np.array(norms);mean=float(np.average(norms.mean(axis=1),weights=repeats))
  history.append({'gain':gain,'conditional_mean_error_norm_mm':mean})
  print('ERROR_CALIBRATION',robot.key,attempt+1,'gain',gain,'mean_mm',mean,'target_mm',target,flush=True)
  realized=[]
  for pi,current in enumerate(states):
   for mi,state in enumerate(current):
    base_error=(state[0][:3,3]-ideal[pi,:3,3])*1000+gain*initial_mu[pi,mi]
    lower=field_at(field,ideal[pi],masses[mi]/robot.rating)[2]
    realized.extend(np.linalg.norm(base_error+draws[pi][mi]@lower.T,axis=1))
  observed=float(np.mean(realized))
  history[-1]['reaudited_realized_mean_error_norm_mm']=observed
  center=MODEL_MEAN_TARGET_MM[robot.key]
  if abs(observed-target)<=.001*target and .8*center<=observed<=1.2*center:
   rejected=[]
   for pi,current in enumerate(states):
    bad=[]
    for mi,state in enumerate(current):
     t,_=robot.read(state[1],actual);pairs=robot.collision_pairs();bodies=robot.view.get_link_transforms()[0]
     floor=t[2,3]<.03 or np.min(bodies[:,2])<.015
     if pairs or floor:bad.append({'mass_kg':masses[mi],'collision_pairs':[list(p) for p in sorted(pairs)],'floor_rejected':bool(floor)})
    if bad:rejected.append((pi,bad))
   if rejected:
    for pi,bad in rejected:
     old=qs[pi].copy();new_q,new_t,stats=sample_poses(robot,rng,1,nominal)
     qs[pi]=new_q[0];ideal[pi]=new_t[0]
     initial_mu[pi]=[field_at(field,ideal[pi],m/robot.rating)[0] for m in masses]
     replacements.append({'pose_id':f'p{pi+1:03d}','old_command_deg':np.rad2deg(old).tolist(),
      'new_command_deg':np.rad2deg(qs[pi]).tolist(),'rejected_conditions':bad,'replacement_sampling':stats})
    print('FINAL_STATE_RESAMPLING',robot.key,[f'p{pi+1:03d}' for pi,_ in rejected],flush=True)
    continue
   field['mean_amplitude_mm']=(gain*np.array(field['mean_amplitude_mm'])).tolist()
   return actual,gain*translation,gain*euler,gain*bias,gain*compliance,states,{
    'method':'scale_fixed_systematic_parameters_then_recompute_native_states',
    'metric':'calibrate shared systematic parameters using realized CSV mean norm with original fixed Gaussian draws; conditional mean reported separately',
    'parameter_gain':gain,'relative_tolerance':TARGET_RELATIVE_TOLERANCE,'history':history,
    'conditional_mean_error_norm_mm':mean,'condition_balanced_mean_error_norm_mm':float(norms.mean()),
    'conditional_mean_norm_by_mass_mm':np.average(norms,axis=0,weights=repeats).tolist(),
    'repeat_noise_scaled':False,'exported_positions_scaled':False,'final_state_pose_replacements':replacements,
    'final_states_screened':len(qs)*len(masses),'final_state_overlap_conditions':0}
  gain*=target/observed
  if not .1<=gain<=8:raise RuntimeError(f'Unreasonable scene parameter gain {gain}')
 raise RuntimeError('Scene total-error calibration failed')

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

def run_scene(robot,plan):
 index=plan['instance_index']
 started=time.time();scene=plan['physical_instance_id'];seed=plan['scene_seed']
 rng=np.random.default_rng(seed);noise_rng=np.random.default_rng(plan['noise_seed']);repeat_rng=np.random.default_rng(plan['repeat_seed'])
 nominal=matrix([1.2+.15*(index%3),-.4+.2*(index%2),.65],R.from_euler('z',15+11*(index%5),degrees=True).as_matrix())
 metadata=robot.metadata();qs,ideal,screening=sample_poses(robot,rng,args.poses,nominal)
 repeats=repeat_rng.integers(1,4,args.poses);reach=metadata['reach_reference_mm']
 target_seed=plan['target_seed'];target_rng=np.random.default_rng(target_seed);model_target=MODEL_MEAN_TARGET_MM[robot.key]
 scene_target=float(target_rng.uniform(.8,1.2)*model_target)
 dt=.55*scene_target;dr=float(np.rad2deg(.45*scene_target/reach));dq=float(np.rad2deg(.35*scene_target/reach))
 translation=rng.uniform(-dt,dt,3);euler=rng.uniform(-dr,dr,3);bias=np.deg2rad(rng.uniform(-dq,dq,6))
 actual=matrix(nominal[:3,3]+translation/1000,R.from_euler('xyz',euler,degrees=True).as_matrix() @ nominal[:3,:3])
 native_checks=check_native(robot,qs,actual);compliance,reference=calibrate_compliance(robot,qs,actual,bias,rng,scene_target)
 field=make_field(robot,ideal,rng,reach,scene_target);masses=metadata['payload_mass_levels_kg']
 actual,translation,euler,bias,compliance,final_states,calibration=calibrate_total_error(
  robot,qs,ideal,nominal,translation,euler,bias,compliance,field,masses,repeats,scene_target,rng,plan["noise_seed"])
 screening['final_state_pose_replacements']=calibration['final_state_pose_replacements']
 screening['final_state_screening']='all final pose/mass conditions checked with native overlap and floor thresholds; rejected poses resampled before exporting'
 gain=calibration['parameter_gain']
 calibration.update(model_target_mean_norm_mm=model_target,scene_target_mean_norm_mm=scene_target,
  scene_target_interval_mm=[.8*model_target,1.2*model_target],target_seed=target_seed,
  initial_parameter_ranges={'installation_translation_axis_halfwidth_mm':dt,'installation_rotation_axis_halfwidth_deg':dr,
   'joint_offset_axis_halfwidth_deg':dq,'unknown_mean_amplitude_mm':[.08*scene_target,.35*scene_target],
   'reference_payload_displacement_mm':[.08*scene_target,.30*scene_target]},
  effective_parameter_ranges={'installation_translation_axis_halfwidth_mm':gain*dt,'installation_rotation_axis_halfwidth_deg':gain*dr,
   'joint_offset_axis_halfwidth_deg':gain*dq,'unknown_mean_amplitude_mm':[gain*.08*scene_target,gain*.35*scene_target],
   'reference_payload_displacement_mm':[gain*.08*scene_target,gain*.30*scene_target]})
 reference['initial_target_displacement_mm']=reference['target_displacement_mm'];reference['target_displacement_mm']*=gain
 ref=np.deg2rad(reference['pose_deg']);before,_=robot.read(ref+bias,actual)
 after,_,_,_,_=static_state(robot,ref,bias,compliance,reference['mass_kg'],actual)
 reference['native_readback_displacement_mm']=float(np.linalg.norm(after[:3,3]-before[:3,3])*1000)
 cfg={'scene_id':scene,'robot_model':robot.key,'seed':seed,'noise_seed':plan['noise_seed'],'repeat_seed':plan['repeat_seed'],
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
  'unknown_field':field,'total_error_calibration':calibration,'pose_sampling':screening,'native_api_checks':native_checks,
  'scene_frame':{'datum':'workstation','up_axis':'Z','gravity_m_s2':[0,0,-9.81]},'isaac_sim_version':list(get_version()),
  'label_rule':'known-source Shapley over 8 counterfactuals; additive unknown TCP position draw',
  'physx_dof_names':robot.names,'auxiliary_joint_positions_rad':{n:float(robot.qinitial[0,i]) for i,n in enumerate(robot.names) if i not in robot.ids}}
 base_targets=BaseTargets(scene,nominal,actual,masses,repeats)
 file=args.output/'data'/f'{scene}.csv';max_residual=0.;max_iterations=0;rows=0;exported_norms=[]
 with file.open('w',encoding='ascii',newline='') as stream:
  writer=None
  for pi,qcmd in enumerate(qs):
   cache={(3,mi):s for mi,s in enumerate(final_states[pi])}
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
    base_targets.condition(pi,mi,states,mu,cov)
    for repeat in range(1,int(repeats[pi])+1):
     noise=mu+l @ noise_rng.normal(size=3);final=positions[7]+noise;total=final-positions[0];exported_norms.append(float(np.linalg.norm(total)))
     base_targets.record(rows,pi,mi,repeat,final)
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
 observed=float(np.mean(exported_norms));calibration['observed_mean_error_norm_mm']=observed
 calibration['observed_p95_error_norm_mm']=float(np.quantile(exported_norms,.95));calibration['observed_max_error_norm_mm']=float(np.max(exported_norms))
 if abs(observed-scene_target)>TARGET_RELATIVE_TOLERANCE*scene_target:raise RuntimeError('Exported scene mean misses target')
 if not .8*model_target<=observed<=1.2*model_target:raise RuntimeError('Exported scene mean outside model interval')
 cfg.update(data_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),native_api_calls=robot.native_calls.copy(),
            maximum_equilibrium_residual_rad=max_residual,maximum_solver_iterations=max_iterations)
 save(args.output/'scenes'/f'{scene}.json',cfg)
 result={'scene_id':scene,'robot_model':robot.key,'csv':f'data/{file.name}','rows':rows,'columns':len(row),'bytes':file.stat().st_size,
         'repeat_histogram':{str(n):int(sum(repeats==n)) for n in (1,2,3)},'sha256':cfg['data_sha256'],
         'target_mean_error_norm_mm':scene_target,'observed_mean_error_norm_mm':observed}
 cfg.update(evaluation_splits=plan['evaluation_splits'],physical_instance_id=scene, physical_spec_sha256=plan['physical_spec_sha256'])
 save(args.output/'scenes'/f'{scene}.json',cfg)
 base_targets.save(args.output/f'{scene}.npz',result['sha256'])
 print('SCENE_DONE',scene,rows,flush=True);return result,metadata


def verify_native(robot, info, model):
 """Replay all terminal states. Recompute counterfactual labels on a pose subset."""
 source=args.output/info['csv']
 with source.open(newline='') as handle:
  rows=list(csv.DictReader(handle))
 cfg=json.loads((args.output/'scenes'/f"{info['scene_id']}.json").read_text())
 tr=lambda xyz: np.asarray(xyz)/1000.
 rot=lambda q:R.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
 nominal=matrix(tr(cfg['nominal_base_position_scene_mm']),rot(cfg['nominal_base_quaternion_wxyz']))
 actual=matrix(nominal[:3,3]+tr(cfg['installation_translation_scene_mm']),R.from_euler('xyz',cfg['installation_euler_scene_deg'],degrees=True).as_matrix()@nominal[:3,:3])
 bias=np.deg2rad(cfg['joint_offset_deg']); comp=np.asarray(cfg['joint_compliance_rad_per_nm'])
 def vec(row, name, unit, axes='xyz'):
  return np.array([float(row[f'{name}_{a}{unit}']) for a in axes])
 max_error=0.;source_delta=0.;orientation_delta=0.;max_angle=0.;n=0
 for row in rows:
  if row['repeat_id']!='1':continue
  n+=1;cmd=np.deg2rad(vec(row,'joint_angle_ideal','_deg',range(1,7)))
  T,_=robot.read(np.deg2rad(vec(row,'joint_angle_actual','_deg',range(1,7))),actual)
  max_error=max(max_error,float(np.linalg.norm(T[:3,3]*1000-vec(row,'tcp_position_actual_raw','_mm'))))
  Q=rot(vec(row,'tcp_quaternion_actual','','wxyz'))
  max_angle=max(max_angle,float(np.rad2deg(R.from_matrix(T[:3,:3]@Q.T).magnitude())))
  if robot.collision_pairs():raise ValueError('final replay collision')
  if int(row['pose_id'][1:]) in [1,101]:
   increments=[]
   for mask in range(8):
    ext=float(row['payload_mass_kg']) if mask&4 else 0.
    frame_=actual if mask&1 else nominal
    q0=cmd+(bias if mask&2 else 0.);q=q0.copy()
    for _ in range(25):
     robot.read(q,frame_);qn=q0+comp*robot.payload_torque(ext)
     if np.max(np.abs(qn-q))<1e-9:break
     q=qn
    increments.append(robot.read(qn,frame_)[0])
   points=np.array([t[:3,3]*1000 for t in increments])
   rotations=np.array([R.from_matrix(t[:3,:3]@increments[0][:3,:3].T).as_rotvec(degrees=True) for t in increments])
   import itertools
   for i,name in enumerate(SOURCES[:3]):
    def marginal(arr):
     dif=[]
     for order in itertools.permutations(range(3)):
      prior=sum(1<<j for j in order[:order.index(i)])
      dif.append(arr[prior|(1<<i)]-arr[prior])
     return np.mean(dif,axis=0)
    source_delta=max(source_delta,float(np.max(np.abs(marginal(points)-vec(row,'position_error_'+name,'_mm')))))
    orientation_delta=max(orientation_delta,float(np.max(np.abs(marginal(rotations)-vec(row,'orientation_error_'+name,'_deg')))))
 assert n==1000 and max_error<.01 and max_angle<.001 and source_delta<.01 and orientation_delta<.001
 return dict(native_replay=n,maximum_position_difference_mm=max_error,maximum_rotation_difference_deg=max_angle,independent_counterfactual_conditions=10,maximum_source_position_difference_mm=source_delta,maximum_source_rotation_difference_deg=orientation_delta)

from scaled import run
try:
 run(args, IsaacRobot, run_scene, verify_native, MODEL_MEAN_TARGET_MM)
finally:
 app.close(skip_cleanup=True)
