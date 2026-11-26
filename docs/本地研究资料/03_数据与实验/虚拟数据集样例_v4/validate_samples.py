"""CSV, field, units, repetition, native replay and native force verification."""
import argparse,csv,hashlib,itertools,json,re,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--original-hashes',type=Path);parser.add_argument('--native',action='store_true');args=parser.parse_args()
folder=args.folder;root=Path(__file__).resolve().parent.parent
if args.original_hashes is None and (folder/'original_file_hashes.json').exists():args.original_hashes=folder/'original_file_hashes.json'
summary=json.loads((folder/'generation_summary.json').read_text(encoding='utf-8'));models=json.loads((folder/'robot_models.json').read_text(encoding='utf-8'))
expected_targets={'ur5':2.,'fanuc_crx10ia':3.,'denso_cobotta_pro1300':3.5,'ur20':4.,
 'fanuc_m710ic50':6.,'kawasaki_rs080n':6.5,'fanuc_m900ib280':7.,'kuka_kr210_l150':7.5}
assert summary['version']=='v4' and summary['model_mean_error_targets_mm']==expected_targets
maxima={'position_closure_mm':0.,'orientation_closure_deg':0.,'field_reconstruction_mm':0.,'static_equilibrium_rad':0.}
sources=['installation','joint','payload','unknown'];datasets=[];all_ids=set();z_all=[];native_scenes=[]

def vec(row,prefix,suffix='',axes='xyz'):return np.array([float(row[f'{prefix}_{i}{suffix}']) for i in axes])

def field(f,position,rotation,mass_fraction):
 delta=np.array(f['center_position_scene_mm'])-position
 dot=np.array(f['center_quaternion_xyzw']) @ rotation.as_quat()
 kernel=np.exp(-np.sum(delta**2,axis=1)/(2*np.array(f['position_width_mm'])**2)-(1-dot**2)/(2*np.array(f['orientation_width'])**2))
 mean=np.array(f['mean_amplitude_mm'])*np.tanh(kernel @ np.array(f['mean_weights'])/(kernel.sum()+.15)+f['mean_bias']+mass_fraction*np.array(f['mean_mass_weights']))
 fs=kernel @ np.array(f['std_weights'])/(kernel.sum()+.15)+f['std_bias']+mass_fraction*np.array(f['std_mass_weights'])
 lower,upper=f['eigen_std_bounds_mm'];std=lower+(upper-lower)/(1+np.exp(-fs));l=np.array(f['covariance_eigenvectors_scene']) @ np.diag(std)
 return mean,l @ l.T,l

documented=[]
for pattern in re.findall(r'^\| `([^`]+)` \|',(root/'02_虚拟数据字段与标注规范.md').read_text(encoding='utf-8'),re.M):
 m=re.search(r'\{([^}]+)\}',pattern)
 if not m:documented.append(pattern);continue
 choices=[str(i) for i in range(1,7)] if m[1]=='1..6' else m[1].split(',')
 documented.extend(pattern[:m.start()]+x+pattern[m.end():] for x in choices)
assert summary['scene_count']==10 and summary['model_count']==8
assert len(list((folder/'data').glob('*.csv')))==10

for dataset in summary['datasets']:
 path=folder/dataset['csv'];assert path.read_bytes().isascii()
 cfg=json.loads((folder/'scenes'/f'{path.stem}.json').read_text(encoding='utf-8'));model=models[cfg['robot_model']]
 with path.open(encoding='ascii',newline='') as file:
  reader=csv.DictReader(file);headers=reader.fieldnames;rows=list(reader)
 assert len(headers)==119 and set(headers)==set(documented)
 assert len(rows)==dataset['rows']==cfg['rows']==sum(cfg['repeat_counts_per_pose'])*5
 assert hashlib.sha256(path.read_bytes()).hexdigest()==dataset['sha256']==cfg['data_sha256']
 assert len({r['sample_id'] for r in rows})==len(rows)
 ids={r['sample_id'] for r in rows};assert not ids & all_ids;all_ids.update(ids)
 assert {r['scene_id'] for r in rows}=={cfg['scene_id']} and {r['robot_model'] for r in rows}=={cfg['robot_model']}
 text={'sample_id','scene_id','robot_model','pose_id'}
 assert all(np.isfinite(float(r[h])) for r in rows for h in headers if h not in text)
 assert {r['pose_id'] for r in rows}=={f'p{i:03d}' for i in range(1,201)}
 expected_repeat=np.random.default_rng(cfg['repeat_seed']).integers(1,4,200);assert np.array_equal(expected_repeat,cfg['repeat_counts_per_pose'])
 assert set(expected_repeat)=={1,2,3}
 assert np.allclose(np.array(cfg['pose_sampling']['joint_ranges_deg']),np.array(model['joint_limits_deg'])+np.array([.1,-.1]),atol=1e-10)
 noise_rng=np.random.default_rng(cfg['noise_seed']);start=0;poses=[];mean_conditions=[];noise_sigmas=[]
 for pose_index,nrepeat in enumerate(expected_repeat):
  command=None;ideal_pose=None;condition_rows=[]
  for mass in cfg['payload_mass_levels_kg']:
   group=rows[start:start+nrepeat];start+=nrepeat;first=group[0];condition_rows.append(first)
   assert all(r['pose_id']==f'p{pose_index+1:03d}' for r in group)
   assert [int(r['repeat_id']) for r in group]==list(range(1,nrepeat+1))
   assert all(int(r['repeat_count'])==nrepeat and float(r['payload_mass_kg'])==mass for r in group)
   qideal=vec(first,'joint_angle_ideal','_deg',range(1,7));qactual=vec(first,'joint_angle_actual','_deg',range(1,7))
   if command is None:command=qideal;ideal_pose=vec(first,'tcp_position_ideal','_mm')
   assert np.array_equal(command,qideal) and np.array_equal(ideal_pose,vec(first,'tcp_position_ideal','_mm'))
   limits=np.array(model['joint_limits_deg']);assert np.all(qactual>=limits[:,0]) and np.all(qactual<=limits[:,1])
   assert np.array_equal(vec(first,'payload_com','_mm'),[0,0,50])
   assert np.allclose(vec(first,'joint_offset','_deg',range(1,7)),cfg['joint_offset_deg'],atol=1e-10)
   assert np.allclose(vec(first,'installation_translation','_mm'),cfg['installation_translation_scene_mm'],atol=1e-10)
   assert np.allclose(vec(first,'installation_euler','_deg',('rx','ry','rz')),cfg['installation_euler_scene_deg'],atol=1e-10)
   assert np.allclose(vec(first,'joint_origin_distance','_mm',range(1,7)),model['joint_origin_distances_mm'],atol=1e-7)
   assert abs(float(first['reach_reference_mm'])-model['reach_reference_mm'])<1e-7
   residual=np.deg2rad(qactual-qideal-np.array(cfg['joint_offset_deg']))-np.array(cfg['joint_compliance_rad_per_nm'])*vec(first,'payload_joint_torque','_nm',range(1,7))
   maxima['static_equilibrium_rad']=max(maxima['static_equilibrium_rad'],float(np.max(np.abs(residual))))
   mu=vec(first,'unknown_mean','_mm');c=np.array([[float(first['unknown_cov_'+ij+'_mm2']) for ij in pairs] for pairs in [('xx','xy','xz'),('xy','yy','yz'),('xz','yz','zz')]])
   eigen=np.linalg.eigvalsh(c);assert np.min(eigen)>0
   lower,upper=cfg['unknown_field']['eigen_std_bounds_mm'];assert np.sqrt(eigen).min()>=lower-1e-10 and np.sqrt(eigen).max()<=upper+1e-10
   assert abs(float(first['unknown_std_rms_mm'])-np.sqrt(np.trace(c)/3))<1e-10
   quat=vec(first,'tcp_quaternion_ideal',axes=('w','x','y','z'));rotation=R.from_quat(quat[[1,2,3,0]])
   fm,fc,l=field(cfg['unknown_field'],ideal_pose,rotation,mass/model['rated_payload_kg'])
   maxima['field_reconstruction_mm']=max(maxima['field_reconstruction_mm'],float(np.max(np.abs(mu-fm))))
   assert np.max(np.abs(fc-c))<1e-10
   expected_noise=fm+noise_rng.normal(size=(nrepeat,3)) @ l.T
   noise_sigmas.append(float(first['unknown_std_rms_mm']));mean_conditions.append(mu)
   invariant=[h for h in headers if h not in {'sample_id','repeat_id'} and not h.startswith(('tcp_position_actual_x','tcp_position_actual_y','tcp_position_actual_z','position_error_total','position_error_unknown'))]
   assert all(all(r[h]==first[h] for r in group) for h in invariant)
   for repeat,row in enumerate(group):
    pi=vec(row,'tcp_position_ideal','_mm');pr=vec(row,'tcp_position_actual_raw','_mm');pa=vec(row,'tcp_position_actual','_mm')
    total=vec(row,'position_error_total','_mm');angle=vec(row,'orientation_error_total','_deg');unknown=vec(row,'position_error_unknown','_mm')
    maxima['position_closure_mm']=max(maxima['position_closure_mm'],float(np.max(np.abs(pa-pi-total))),float(np.max(np.abs(sum(vec(row,'position_error_'+s,'_mm') for s in sources)-total))),float(np.max(np.abs(pa-pr-unknown))))
    maxima['orientation_closure_deg']=max(maxima['orientation_closure_deg'],float(np.max(np.abs(sum(vec(row,'orientation_error_'+s,'_deg') for s in sources)-angle))))
    assert np.max(np.abs(unknown-expected_noise[repeat]))<1e-7
    z_all.append(np.linalg.solve(np.linalg.cholesky(c),unknown-mu))
    assert np.array_equal(vec(row,'orientation_error_unknown','_deg'),[0,0,0])
    rotations={}
    for state in ['ideal','actual']:
     q=vec(row,'tcp_quaternion_'+state,axes=('w','x','y','z'));assert abs(np.linalg.norm(q)-1)<1e-10 and q[0]>=0
     rot=R.from_quat(q[[1,2,3,0]]);rotations[state]=rot
     e=R.from_euler('xyz',vec(row,'tcp_euler_'+state,'_deg',('rx','ry','rz')),degrees=True)
     assert (rot.inv()*e).magnitude()<1e-9
    assert np.max(np.abs((rotations['actual']*rotations['ideal'].inv()).as_rotvec(degrees=True)-angle))<1e-7
    assert abs(np.linalg.norm(total)-float(row['position_error_total_norm_mm']))<1e-7
    assert abs(np.linalg.norm(angle)-float(row['orientation_error_total_norm_deg']))<1e-8
   if nrepeat>1:assert len({tuple(vec(r,'position_error_unknown','_mm')) for r in group})==nrepeat
  poses.append(condition_rows)
 assert start==len(rows) and np.max(np.ptp(mean_conditions,axis=0))>1e-4
 cal=cfg['total_error_calibration'];target=cal['scene_target_mean_norm_mm'];center=expected_targets[cfg['robot_model']]
 assert abs(target-np.random.default_rng(cal['target_seed']).uniform(.8,1.2)*center)<1e-12
 assert cal['model_target_mean_norm_mm']==center and cal['scene_target_interval_mm']==[.8*center,1.2*center]
 assert cal['repeat_noise_scaled'] is False and cal['exported_positions_scaled'] is False
 observed=np.array([float(r['position_error_total_norm_mm']) for r in rows]);observed_mean=float(observed.mean())
 conditional=np.array([np.linalg.norm(vec(r,'tcp_position_actual_raw','_mm')+vec(r,'unknown_mean','_mm')-vec(r,'tcp_position_ideal','_mm')) for r in rows])
 assert abs(observed_mean-target)<=.01*target and .8*center<=observed_mean<=1.2*center
 assert abs(observed_mean-cal['observed_mean_error_norm_mm'])<1e-8
 assert abs(float(conditional.mean())-cal['conditional_mean_error_norm_mm'])<1e-7
 assert abs(dataset['observed_mean_error_norm_mm']-observed_mean)<1e-8
 expected_noise_bounds={'ur5':[.002,.008],'ur20':[.003,.012],'fanuc_crx10ia':[.003,.012],
  'denso_cobotta_pro1300':[.003,.012]}.get(cfg['robot_model'],[.005,.020])
 assert cfg['unknown_field']['eigen_std_bounds_mm']==expected_noise_bounds
 previous=root/'虚拟数据集样例_v3'/'data'/path.name
 noise_unchanged=None
 if previous.exists():
  with previous.open(encoding='ascii',newline='') as old_file:old_rows=list(csv.DictReader(old_file))
  assert len(old_rows)==len(rows)
  replaced={p['pose_id'] for p in cal['final_state_pose_replacements']}
  for old,new in zip(old_rows,rows):
   assert old['sample_id']==new['sample_id']
   if new['pose_id'] in replaced:continue
   for h in headers:
    if h.startswith(('joint_angle_ideal_','tcp_position_ideal_','unknown_cov_','unknown_std_rms')):assert old[h]==new[h],(path.name,h)
  noise_unchanged=True
 datasets.append({'csv':path.name,'robot_model':cfg['robot_model'],'rows':len(rows),'columns':119,'unique_poses':200,'repeat_histogram':dataset['repeat_histogram'],
                  'target_mean_error_norm_mm':target,'observed_mean_error_norm_mm':observed_mean,
                  'relative_target_difference':abs(observed_mean-target)/target,
                  'p95_error_norm_mm':float(np.quantile(observed,.95)),'maximum_error_norm_mm':float(observed.max()),
                  'per_mass_mean_error_norm_mm':{str(m):float(np.mean([float(r['position_error_total_norm_mm']) for r in rows if float(r['payload_mass_kg'])==m])) for m in cfg['payload_mass_levels_kg']},
                  'v3_unreplaced_target_poses_and_noise_covariances_unchanged':noise_unchanged,
                  'final_state_resampled_pose_count':len({p['pose_id'] for p in cal['final_state_pose_replacements']}),
                  'observed_unknown_std_rms_range_mm':[min(noise_sigmas),max(noise_sigmas)]})
 native_scenes.append((cfg,poses))
assert len(all_ids)==summary['total_rows']
assert maxima['position_closure_mm']<1e-7 and maxima['orientation_closure_deg']<1e-8
assert maxima['static_equilibrium_rad']<4e-7 and maxima['field_reconstruction_mm']<1e-8
z=np.array(z_all);assert np.max(np.abs(z.mean(0)))<.04 and np.max(np.abs(np.cov(z.T)-np.eye(3)))<.05

native_result=None
if args.native:
 from isaacsim import SimulationApp
 app=SimulationApp({'headless':True,'width':64,'height':64,'anti_aliasing':0})
 from isaac_robot import IsaacRobot,MODELS,matrix
 maxp=0.;maxr=0.;maxt=0.;maxfd=0.;sourcep=0.;sourcer=0.;replayed=0;collisions=0
 try:
  for cfg,poses in native_scenes:
   robot=IsaacRobot(next(m for m in MODELS if m[0]==cfg['robot_model']))
   nominal=matrix(np.array(cfg['nominal_base_position_scene_mm'])/1000,R.from_quat(np.array(cfg['nominal_base_quaternion_wxyz'])[[1,2,3,0]]).as_matrix())
   actual=matrix(nominal[:3,3]+np.array(cfg['installation_translation_scene_mm'])/1000,R.from_euler('xyz',cfg['installation_euler_scene_deg'],degrees=True).as_matrix() @ nominal[:3,:3])
   for name,value in cfg['auxiliary_joint_positions_rad'].items():robot.qfull[0,robot.names.index(name)]=value
   c=np.array(cfg['joint_compliance_rad_per_nm']);bias=np.deg2rad(cfg['joint_offset_deg'])
   for pi,conditions in enumerate(poses):
    command=np.deg2rad(vec(conditions[0],'joint_angle_ideal','_deg',range(1,7)))
    t,_=robot.read(command,nominal);err=np.linalg.norm(t[:3,3]*1000-vec(conditions[0],'tcp_position_ideal','_mm'));maxp=max(maxp,float(err))
    if err>.01:print('BAD_NOMINAL',cfg['scene_id'],pi,err,command.tolist(),(t[:3,3]*1000).tolist(),vec(conditions[0],'tcp_position_ideal','_mm').tolist(),flush=True);raise RuntimeError('Nominal replay discrepancy')
    assert not robot.collision_pairs(),(cfg['scene_id'],pi,'nominal collision')
    for row in conditions:
     qa=np.deg2rad(vec(row,'joint_angle_actual','_deg',range(1,7)));t,_=robot.read(qa,actual)
     current_error=float(np.linalg.norm(t[:3,3]*1000-vec(row,'tcp_position_actual_raw','_mm')))
     if current_error>.01:print('BAD_ACTUAL',cfg['scene_id'],pi,row['payload_mass_kg'],current_error,qa.tolist(),(t[:3,3]*1000).tolist(),vec(row,'tcp_position_actual_raw','_mm').tolist(),flush=True);raise RuntimeError('Actual replay discrepancy')
     maxp=max(maxp,current_error);replayed+=1
     bodies=robot.view.get_link_transforms()[0]
     assert t[2,3]>=.03 and np.min(bodies[:,2])>=.015,(cfg['scene_id'],pi,'final-state floor threshold')
     quat=vec(row,'tcp_quaternion_actual',axes=('w','x','y','z'));maxr=max(maxr,float((R.from_matrix(t[:3,:3]).inv()*R.from_quat(quat[[1,2,3,0]])).magnitude()*180/np.pi))
     # Nominal candidate collision freedom is guaranteed. Count final-state overlaps separately.
     if robot.collision_pairs():collisions+=1
     if pi%40==0:
      mass=float(row['payload_mass_kg']);torque=robot.payload_torque(mass);saved=vec(row,'payload_joint_torque','_nm',range(1,7))
      maxt=max(maxt,float(np.max(np.abs(torque-saved))))
      if mass>0:
       j=robot.jacobian();reference=j.T @ [0,0,-9.81*mass]
       maxfd=max(maxfd,float(np.max(np.abs(torque-reference))))
     if pi%100==0:
      counter=[]
      for mask in range(8):
       base=actual if mask&1 else nominal;b=bias if mask&2 else np.zeros(6);mass=float(row['payload_mass_kg']) if mask&4 else 0
       q=command+b
       for _ in range(25):
        robot.read(q,base);next_q=command+b+c*robot.payload_torque(mass)
        if np.max(np.abs(next_q-q))<1e-9:q=next_q;break
        q=next_q
       counter.append(robot.read(q,base)[0])
      ps=np.array([t[:3,3]*1000 for t in counter]);rs=np.array([R.from_matrix(t[:3,:3] @ counter[0][:3,:3].T).as_rotvec(degrees=True) for t in counter]);pc=np.zeros((3,3));rc=np.zeros((3,3))
      for order in itertools.permutations(range(3)):
       old=0
       for i in order:
        new=old | (1<<i);pc[i]+=(ps[new]-ps[old])/6;rc[i]+=(rs[new]-rs[old])/6;old=new
      for i,s in enumerate(sources[:3]):
       sourcep=max(sourcep,float(np.max(np.abs(pc[i]-vec(row,'position_error_'+s,'_mm')))))
       sourcer=max(sourcer,float(np.max(np.abs(rc[i]-vec(row,'orientation_error_'+s,'_deg')))))
   robot.close();print('NATIVE_VALIDATED',cfg['scene_id'],flush=True)
  print('NATIVE_MAXIMA',maxp,maxr,maxt,maxfd,sourcep,sourcer,'overlap_conditions',collisions,flush=True)
  assert maxp<.01 and maxr<.001 and maxt<.1 and maxfd<.2 and sourcep<.01 and sourcer<.001
  assert collisions==0,('Final-state collision conditions',collisions)
  native_result={'conditions_replayed':replayed,'maximum_position_difference_mm':maxp,'maximum_orientation_difference_deg':maxr,
                 'maximum_saved_torque_difference_nm':maxt,'maximum_gravity_vs_jacobian_difference_nm':maxfd,
                 'maximum_source_position_difference_mm':sourcep,'maximum_source_orientation_difference_deg':sourcer,
                 'final_state_overlap_conditions':collisions}
 except BaseException:
  import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();app.close(skip_cleanup=True)
  raise

unchanged=None
if args.original_hashes:
 original=json.loads(args.original_hashes.read_text(encoding='utf-8-sig'))
 assert all(hashlib.sha256(Path(x['Path']).read_bytes()).hexdigest().upper()==x['SHA256'] for x in original);unchanged=len(original)
links=0
for doc in root.rglob('*.md'):
 for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
  if '://' not in target:
   if (doc.parent/target.split('#')[0]).name=='validation_summary.json' and not (doc.parent/target.split('#')[0]).exists():continue
   assert (doc.parent/target.split('#')[0]).exists(),(doc,target)
   links+=1
result={'status':'passed','version':'v4','scene_count':10,'total_rows':len(all_ids),'columns':119,'datasets':datasets,
        'error_magnitude_targets_passed':True,'model_mean_error_targets_mm':expected_targets,
        'maximum_residuals':maxima,'standardized_noise_mean':z.mean(0).tolist(),'standardized_noise_covariance':np.cov(z.T).tolist(),
        'original_files_unchanged':unchanged,'documentation_links_checked':links,'native_replay':native_result}
(folder/'validation_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2,ensure_ascii=True),flush=True)
if args.native:app.close(skip_cleanup=True)
