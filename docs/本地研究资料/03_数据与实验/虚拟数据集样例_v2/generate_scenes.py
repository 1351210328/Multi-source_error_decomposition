"""Run with Isaac Sim python.bat. Static PhysX state readback + explicit compliance."""
import argparse
from pathlib import Path
import csv, itertools, json, math, time, hashlib
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--poses',type=int,default=200)
parser.add_argument('--scenes',type=int,default=10)
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':64,'height':64,'anti_aliasing':0})
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, UsdPhysics, Gf
import omni.usd, omni.timeline
import omni.physics.tensors as tensors
from robot_kinematics import MODELS, Robot, transform, quaternion_wxyz
from isaacsim.core.version import get_version

RANGES={
    'small':(.5,.02,.01,(.02,.3),(.005,.08),(.02,.3)),
    'medium':(1,.03,.02,(.05,.6),(.01,.15),(.05,.6)),
    'large':(2,.05,.03,(.1,1.2),(.02,.25),(.1,1.2))}
AXES='xyz'
SOURCES=('installation','joint','payload','unknown')
def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n',encoding='utf-8')

def vector(row,prefix,values,suffix='',axes=AXES):
    for axis,value in zip(axes,values): row[f'{prefix}_{axis}{suffix}']=float(value)

def sample_poses(robot,rng,n):
    lo=np.maximum(robot.limits[:,0]+3,np.array(robot.center_deg)-np.array(robot.span_deg))
    hi=np.minimum(robot.limits[:,1]-3,np.array(robot.center_deg)+np.array(robot.span_deg))
    candidates=np.deg2rad(rng.uniform(lo,hi,size=(max(2400,n*12),6)))
    valid=[]; points=[]
    for q in candidates:
        t,o,_=robot.fk(q)
        if t[2,3]>.10 and np.min(o[:,2])>-.015:
            valid.append(q);points.append(t[:3,3])
    if len(valid)<n*2: raise RuntimeError(f'Insufficient above-floor candidates: {robot.key} {len(valid)}')
    valid=np.array(valid); points=np.array(points)
    # Hold out the high-X region in nominal base coordinates (scene-oriented region).
    cutoff=float(np.quantile(points[:,0],.8)); inside=np.flatnonzero(points[:,0]<cutoff); outside=np.flatnonzero(points[:,0]>=cutoff)
    n_local=round(n*.25); n_hold=round(n*.15); n_scatter=n-n_local-n_hold
    selected=list(rng.choice(inside,n_scatter,replace=False)); qs=[valid[i] for i in selected]
    groups=['workspace']*n_scatter
    anchors=qs[:5]; attempts=0
    while len(qs)<n_scatter+n_local:
        attempts+=1
        if attempts>10000: raise RuntimeError('Local neighborhood sampling failed')
        q=anchors[(len(qs)-n_scatter)%len(anchors)]+np.deg2rad(rng.normal(0,2.5,6))
        t,o,_=robot.fk(q)
        if np.all(q>np.deg2rad(lo)) and np.all(q<np.deg2rad(hi)) and t[2,3]>.10 and np.min(o[:,2])>-.015 and t[0,3]<cutoff:
            qs.append(q);groups.append('local')
    qs.extend(valid[i] for i in rng.choice(outside,n_hold,replace=False));groups+=['heldout_region']*n_hold
    # Commands are representable in PhysX float32 before any source is enabled.
    qs=np.asarray(qs,dtype=np.float32).astype(float)
    return qs,groups,{'nominal_base_x_cutoff_mm':cutoff*1000,'nominal_base_tcp_min_z_mm':100,
        'joint_origin_min_z_mm':-15,'sampling_joint_ranges_deg':np.column_stack([lo,hi]).tolist(),
        'collision_check':'joint limits and nominal floor clearance only; no mesh self-collision or obstacle certification'}

def make_field(robot,poses,ideal,rng):
    dt,dr,dq,amp,sigma,deflect=RANGES[robot.size]
    centers=rng.choice(len(poses),min(32,len(poses)),replace=False)
    q=Rotation.from_matrix(ideal[centers,:3,:3]).as_quat()
    ortho,_=np.linalg.qr(rng.normal(size=(3,3)))
    return {'type':'smooth_pose_payload_gaussian','conditioning':'nominal TCP position/orientation in scene frame and mass/rated_payload',
        'center_position_scene_mm':(ideal[centers,:3,3]*1000).tolist(),'center_quaternion_xyzw':q.tolist(),
        'position_width_mm':rng.uniform(.08,.4,len(centers)).__mul__(robot.reach*1000).tolist(),
        'orientation_width':rng.uniform(.25,.8,len(centers)).tolist(),
        'mean_weights':rng.normal(0,1.8,(len(centers),3)).tolist(),'std_weights':rng.normal(0,1.8,(len(centers),3)).tolist(),
        'mean_bias':rng.normal(0,.3,3).tolist(),'std_bias':rng.normal(0,.3,3).tolist(),
        'mean_mass_weights':rng.normal(0,1,3).tolist(),'std_mass_weights':rng.normal(0,1,3).tolist(),
        'mean_amplitude_mm':rng.uniform(*amp,3).tolist(),'eigen_std_bounds_mm':list(sigma),'covariance_eigenvectors_scene':ortho.tolist(),
        'orientation_error':'zero; unknown noise is position only'}

def evaluate_field(field,p_mm,rot,mass_ratio):
    centers=np.array(field['center_position_scene_mm']); widths=np.array(field['position_width_mm'])
    q=Rotation.from_matrix(rot).as_quat(); dots=np.array(field['center_quaternion_xyzw']) @ q
    basis=np.exp(-.5*np.sum((centers-p_mm)**2,axis=1)/widths**2-.5*(1-dots**2)/np.array(field['orientation_width'])**2)
    norm=basis.sum()+.15
    fm=basis @ np.array(field['mean_weights'])/norm+np.array(field['mean_bias'])+mass_ratio*np.array(field['mean_mass_weights'])
    fs=basis @ np.array(field['std_weights'])/norm+np.array(field['std_bias'])+mass_ratio*np.array(field['std_mass_weights'])
    mu=np.array(field['mean_amplitude_mm'])*np.tanh(fm)
    low,high=field['eigen_std_bounds_mm'];std=low+(high-low)/(1+np.exp(-fs))
    eigen=np.array(field['covariance_eigenvectors_scene']); covariance=(eigen*std**2) @ eigen.T
    return mu,covariance,eigen @ np.diag(std)

def solve_static(robot,qcmd,bias,compliance,mass,base_rotation):
    q=qcmd+bias
    for iteration in range(50):
        new=qcmd+bias+compliance*robot.torque(q,mass,base_rotation)
        if np.max(np.abs(new-q))<1e-12: return new,iteration+1
        q=new
    raise RuntimeError('Static compliance did not converge')

def shapley(values):
    out=np.zeros((3,3))
    for i in range(3):
        for mask in range(8):
            if mask & (1<<i): continue
            size=mask.bit_count();weight=math.factorial(size)*math.factorial(2-size)/6
            out[i]+=weight*(values[mask | (1<<i)]-values[mask])
    return out

class PhysXReader:
    def __init__(self,robot):
        self.robot=robot; ctx=omni.usd.get_context();ctx.new_stage();self.stage=ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(self.stage,1);UsdGeom.SetStageUpAxis(self.stage,UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(self.stage,'/World')
        physics=UsdPhysics.Scene.Define(self.stage,'/World/physicsScene')
        physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81)
        prim=self.stage.DefinePrim('/World/robot','Xform');prim.GetReferences().AddReference(str(robot.path))
        # Placement is controlled through root transforms. Do not time-integrate dynamics.
        for p in self.stage.Traverse():
            if p.IsA(UsdPhysics.Joint) and p.GetName()=='P2_01': UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
        from pxr import UsdUtils
        from omni.physx import get_physx_simulation_interface
        self.physics=get_physx_simulation_interface()
        self.stage_id=UsdUtils.StageCache.Get().Insert(self.stage).ToLongInt()
        self.physics.attach_stage(self.stage_id)
        self.physics.simulate(1/60,0.0);self.physics.fetch_results()
        self.sim=tensors.create_simulation_view('numpy',stage_id=self.stage_id);self.sim.set_subspace_roots('/')
        articulation_paths=[str(p.GetPath()) for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        print('ARTICULATION_PATHS',robot.key,articulation_paths,flush=True)
        self.view=self.sim.create_articulation_view(articulation_paths[0])
        if self.view.count != 1: raise RuntimeError(f'{robot.key}: expected one articulation, got {self.view.count}')
        self.names=list(self.view.shared_metatype.dof_names); self.links=list(self.view.shared_metatype.link_names)
        self.ids=[self.names.index(name) for name in robot.names]
        self.last_idx=self.links.index(robot.last_name)
        self.qfull=self.view.get_dof_positions().copy();self.initial_q=self.qfull.copy()
        self.indices=np.array([0],np.uint32);self.count=0
        # Tensor root may be a fixed-merged body. Find base relative to tensor root in the source asset.
        root_name=self.links[0]
        source_root=next(p for p in robot.stage.Traverse() if p.GetName()==root_name and p.HasAPI(UsdPhysics.RigidBodyAPI))
        from robot_kinematics import gf_transform
        source_t=gf_transform(UsdGeom.XformCache().GetLocalToWorldTransform(source_root))
        self.root_to_base=np.linalg.inv(source_t) @ robot.base_initial
        self.max_fk_mm=0.;self.max_fk_deg=0.
        print('PHYSX_READY',robot.key,self.names,self.links,flush=True)

    def read(self,q,base):
        self.qfull[0,self.ids]=np.asarray(q,np.float32)
        self.view.set_dof_positions(self.qfull,self.indices)
        root=base @ np.linalg.inv(self.root_to_base)
        quat=Rotation.from_matrix(root[:3,:3]).as_quat()
        self.view.set_root_transforms(np.array([[*root[:3,3],*quat]],np.float32),self.indices)
        self.sim.update_articulations_kinematic()
        raw=self.view.get_link_transforms()[0,self.last_idx]
        result=transform(raw[:3],Rotation.from_quat(raw[3:]).as_matrix()) @ self.robot.last_to_tcp
        qa=self.view.get_dof_positions()[0,self.ids].astype(float)
        analytical=base @ self.robot.fk(qa)[0]
        err=np.linalg.norm(result[:3,3]-analytical[:3,3])*1000
        errr=Rotation.from_matrix(result[:3,:3] @ analytical[:3,:3].T).magnitude()*180/np.pi
        self.max_fk_mm=max(self.max_fk_mm,float(err));self.max_fk_deg=max(self.max_fk_deg,float(errr))
        if err>.03 or errr>.003: raise RuntimeError(f'FK/readback mismatch {self.robot.key}: {err} mm {errr} deg')
        self.count+=1
        return result,qa

    def close(self):
        self.sim.invalidate()
        self.physics.detach_stage()

def run_scene(robot,reader,index):
    scene_id=f'scene_{index:03d}_{robot.key}';seed=2026110900+index;rng=np.random.default_rng(seed)
    noise_rng=np.random.default_rng(seed+100000)
    qs,groups,screening=sample_poses(robot,rng,args.poses)
    nominal_t=np.array([1.2+.15*(index%3),-.4+.2*(index%2),.65])
    nominal_r=Rotation.from_euler('z',15+11*(index%5),degrees=True).as_matrix()
    nominal=transform(nominal_t,nominal_r)
    dt,dr,dq,amplitude,sigma,deflect=RANGES[robot.size]
    delta_t=rng.uniform(-dt,dt,3);delta_euler=rng.uniform(-dr,dr,3)
    actual=transform(nominal_t+delta_t/1000,Rotation.from_euler('xyz',delta_euler,degrees=True).as_matrix() @ nominal_r)
    bias=np.deg2rad(rng.uniform(-dq,dq,6))
    ideal_analytic=np.array([nominal @ robot.fk(q)[0] for q in qs])
    field=make_field(robot,qs,ideal_analytic,rng)
    target_deflection=float(rng.uniform(*deflect));shape=np.exp(rng.uniform(-.7,.7,6))
    refq=robot.center;refmass=robot.rating*.25
    t,o,axes=robot.fk(refq+bias)
    jac=np.cross(axes,t[:3,3]-o).T
    linear=np.linalg.norm(jac @ (shape*robot.torque(refq+bias,refmass,actual[:3,:3])))
    if linear<1e-10: raise RuntimeError('Invalid compliance reference')
    compliance=shape*(target_deflection/1000)/linear
    refdef,_=solve_static(robot,refq,bias,compliance,refmass,actual[:3,:3])
    reference_measured=np.linalg.norm(robot.fk(refdef)[0][:3,3]-robot.fk(refq+bias)[0][:3,3])*1000
    metadata=robot.metadata();masses=metadata['payload_mass_levels_kg']
    config={'scene_id':scene_id,'robot_model':robot.key,'seed':seed,'noise_seed':seed+100000,
        'rows':args.poses*len(masses)*5,'unique_poses':args.poses,'repeat_count':5,
        'nominal_base_position_scene_mm':(nominal_t*1000).tolist(),'nominal_base_quaternion_wxyz':quaternion_wxyz(nominal_r).tolist(),
        'installation_translation_scene_mm':delta_t.tolist(),'installation_euler_scene_deg':delta_euler.tolist(),
        'installation_transform_rule':'t_actual=t_nominal+delta_t_scene; R_actual=R_delta_scene@R_nominal; rotation about mounting origin',
        'joint_offset_deg':np.rad2deg(bias).tolist(),'joint_compliance_rad_per_nm':compliance.tolist(),
        'compliance_reference_pose_deg':np.rad2deg(refq).tolist(),'compliance_reference_mass_kg':refmass,
        'compliance_reference_target_mm':target_deflection,'compliance_reference_result_mm':reference_measured,
        'payload_mass_levels_kg':masses,'payload_com_flange_mm':[0,0,50],
        'self_weight_and_tool':'assumed compensated; payload_mass_kg is additional mass',
        'payload_response_method':'analytic_static_compliance_then_physx_readback',
        'unknown_field':field,'pose_screening':screening,
        'scene_frame':{'datum':'workstation','up_axis':'Z','gravity_m_s2':[0,0,-9.81]},
        'isaac_sim_version':list(get_version()),
        'label_rule':'three known-source Shapley marginals over all 8 masks; unknown added once at TCP after readback',
        'physx_dof_names':reader.names,'auxiliary_joint_positions_rad':{name:float(reader.initial_q[0,i]) for i,name in enumerate(reader.names) if i not in reader.ids}}
    output=args.output/'data'/f'{scene_id}.csv'
    maxiterations=0;readstart=reader.count;start=time.time();known_cache={};zero_baseline=None
    with output.open('w',encoding='ascii',newline='') as file:
        writer=None
        for pi,(qcmd,group) in enumerate(zip(qs,groups)):
            for mi,mass in enumerate(masses):
                transforms=[];joint_actuals=[]
                for mask in range(8):
                    base=actual if mask&1 else nominal
                    b=bias if mask&2 else np.zeros(6)
                    enabled_mass=mass if mask&4 else 0
                    q,iterations=solve_static(robot,qcmd,b,compliance,enabled_mass,base[:3,:3])
                    maxiterations=max(maxiterations,iterations)
                    if np.any(np.rad2deg(q)<robot.limits[:,0]) or np.any(np.rad2deg(q)>robot.limits[:,1]): raise RuntimeError('Joint limit exceeded')
                    cachekey=(pi,mask&3,mi if mask&4 else 0)
                    if cachekey not in known_cache: known_cache[cachekey]=reader.read(q,base)
                    t,qa=known_cache[cachekey]; transforms.append(t);joint_actuals.append(qa)
                ideal=transforms[0];raw=transforms[7];qa=joint_actuals[7]
                positions=np.array([t[:3,3]*1000 for t in transforms])
                rotations=np.array([Rotation.from_matrix(t[:3,:3] @ ideal[:3,:3].T).as_rotvec(degrees=True) for t in transforms])
                contributions_p=shapley(positions);contributions_r=shapley(rotations)
                mu,cov,l=evaluate_field(field,ideal[:3,3]*1000,ideal[:3,:3],mass/robot.rating)
                for repeat in range(1,6):
                    unknown=mu+l @ noise_rng.normal(size=3)
                    final=positions[7]+unknown;total=final-positions[0]
                    row={'sample_id':f'{scene_id}_p{pi+1:03d}_m{mi}_r{repeat}','scene_id':scene_id,
                        'robot_model':robot.key,'pose_id':f'p{pi+1:03d}','pose_group':group,'repeat_id':repeat,
                        'payload_mass_kg':mass,'rated_payload_kg':robot.rating,'reach_reference_mm':robot.reach*1000}
                    vector(row,'payload_com',(0,0,50),'_mm')
                    vector(row,'joint_origin_distance',metadata['joint_origin_distances_mm'],'_mm',range(1,7))
                    vector(row,'joint_angle_ideal',np.rad2deg(qcmd),'_deg',range(1,7))
                    vector(row,'joint_angle_actual',np.rad2deg(qa),'_deg',range(1,7))
                    vector(row,'joint_offset',np.rad2deg(bias),'_deg',range(1,7))
                    vector(row,'joint_payload_deflection',np.rad2deg(qa-qcmd-bias),'_deg',range(1,7))
                    vector(row,'installation_translation',delta_t,'_mm')
                    vector(row,'installation_euler',delta_euler,'_deg',('rx','ry','rz'))
                    vector(row,'tcp_position_ideal',positions[0],'_mm')
                    vector(row,'tcp_position_actual_raw',positions[7],'_mm')
                    vector(row,'tcp_position_actual',final,'_mm')
                    for state,t in [('ideal',ideal),('actual',raw)]:
                        vector(row,'tcp_euler_'+state,Rotation.from_matrix(t[:3,:3]).as_euler('xyz',degrees=True),'_deg',('rx','ry','rz'))
                        vector(row,'tcp_quaternion_'+state,quaternion_wxyz(t[:3,:3]),axes=('w','x','y','z'))
                    vector(row,'position_error_total',total,'_mm')
                    row['position_error_total_norm_mm']=float(np.linalg.norm(total))
                    vector(row,'orientation_error_total',rotations[7],'_deg')
                    row['orientation_error_total_norm_deg']=float(np.linalg.norm(rotations[7]))
                    for si,source in enumerate(SOURCES):
                        vector(row,'position_error_'+source,contributions_p[si] if si<3 else unknown,'_mm')
                        vector(row,'orientation_error_'+source,contributions_r[si] if si<3 else np.zeros(3),'_deg')
                    vector(row,'unknown_mean',mu,'_mm')
                    for ax,(a,b) in zip(('xx','yy','zz','xy','xz','yz'),((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))): row[f'unknown_cov_{ax}_mm2']=float(cov[a,b])
                    row['unknown_std_rms_mm']=float(np.sqrt(np.trace(cov)/3))
                    if writer is None: writer=csv.DictWriter(file,fieldnames=list(row));writer.writeheader()
                    writer.writerow({k:format(v,'.12g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
            if (pi+1)%50==0: print('PROGRESS',scene_id,pi+1,'poses',round(time.time()-start,1),'seconds',flush=True)
    config['physx_pose_readbacks']=reader.count-readstart;config['maximum_static_solver_iterations']=maxiterations
    config['data_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
    write_json(args.output/'scenes'/f'{scene_id}.json',config)
    print('SCENE_DONE',scene_id,'rows',args.poses*25,'fk_mm',reader.max_fk_mm,flush=True)
    return {'scene_id':scene_id,'robot_model':robot.key,'csv':f'data/{output.name}','rows':args.poses*25,
        'bytes':output.stat().st_size,'physx_pose_readbacks':config['physx_pose_readbacks'],
        'maximum_fk_position_residual_mm':reader.max_fk_mm,'maximum_fk_orientation_residual_deg':reader.max_fk_deg,
        'sha256':config['data_sha256']}

def main():
    for part in ('data','scenes'): (args.output/part).mkdir(parents=True,exist_ok=True)
    plan=list(range(8))+[0,6];plan=plan[:args.scenes]
    summaries=[];model_metadata={}
    for idx,model_idx in enumerate(plan,1):
        robot=Robot(MODELS[model_idx]); model_metadata[robot.key]=robot.metadata()
        reader=PhysXReader(robot)
        try: summaries.append(run_scene(robot,reader,idx))
        finally: reader.close()
        write_json(args.output/'robot_models.json',model_metadata)
        write_json(args.output/'generation_summary.json',{'generated_date':'2026-11-09','isaac_sim_version':list(get_version()),'generator':'Isaac Sim standalone headless Python / PhysX tensor readback',
            'coordinate_frame':'scene','rows_per_csv':args.poses*25,'total_rows':sum(s['rows'] for s in summaries),
            'scene_count':len(summaries),'model_count':len(model_metadata),'datasets':summaries,
            'physics_method':'static compliance injected into q; no time-integrated flexible-body simulation',
            'collision_scope':'joint limits and nominal floor clearance; no mesh collision certification',
            'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print('GENERATION_COMPLETE',sum(s['rows'] for s in summaries),flush=True)

try: main()
except BaseException:
    import traceback,sys
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush()
finally: app.close(skip_cleanup=True)
