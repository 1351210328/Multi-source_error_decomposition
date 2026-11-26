"""Asset metadata and native PhysX access. No hand-written FK, IK or Jacobian."""
from pathlib import Path
import hashlib, json
import numpy as np
from scipy.spatial.transform import Rotation as R
from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysicsSchemaTools, Gf
import omni.usd
import omni.physics.tensors as tensors
from omni.physx import get_physx_simulation_interface, get_physx_scene_query_interface, get_physx_interface

ASSET_ROOT=Path('/mnt/sda/ubuntu/isaac-sim-development/isaac-sim-assets/Assets/Isaac/6.0/Isaac/Robots')
MODELS=[
 ('ur5','UR5','UniversalRobots/ur5/ur5.usd',5,'small'),
 ('ur20','UR20','UniversalRobots/ur20/ur20.usd',20,'medium'),
 ('fanuc_crx10ia','FANUC CRX-10iA','Fanuc/crx10ia/crx10ia.usd',10,'medium'),
 ('fanuc_m710ic50','FANUC M-710iC/50','Fanuc/m710ic_50/m710ic_50.usd',50,'large'),
 ('denso_cobotta_pro1300','DENSO COBOTTA PRO 1300','Denso/CobottaPro1300/cobotta_pro_1300.usd',12,'medium'),
 ('kawasaki_rs080n','Kawasaki RS080N','Kawasaki/RS080N/rs080n_onrobot_rg2.usd',80,'large'),
 ('kuka_kr210_l150','KUKA KR210 L150','Kuka/KR210_L150/kr210_l150.usd',150,'large'),
 ('fanuc_m900ib280','FANUC M-900iB/280','Fanuc/m900ib280/m900ib280.usd',280,'large')]

def matrix(position=(0,0,0),rotation=None):
 t=np.eye(4);t[:3,3]=position
 if rotation is not None:t[:3,:3]=rotation
 return t

def usd_matrix(m):return np.array(m,dtype=float).T.copy()

def frame(j,side):
 p=getattr(j,f'GetLocalPos{side}Attr')().Get();q=getattr(j,f'GetLocalRot{side}Attr')().Get()
 return matrix(p,R.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix())

def wxyz(rotation):
 q=R.from_matrix(rotation).as_quat()
 if q[3]<0:q=-q
 return q[[3,0,1,2]]

class IsaacRobot:
 def __init__(self,spec):
  self.record=spec
  self.key,self.label,self.relative,self.rating,self.size=[spec[k] for k in ('key','label','asset_relative_path','reference_payload_kg','size_band')]
  self.path=ASSET_ROOT/self.relative
  if hashlib.sha256(self.path.read_bytes()).hexdigest()!=spec['asset_sha256']:raise ValueError('Source asset fingerprint mismatch')
  self.source=Usd.Stage.Open(str(self.path));self.source_root=str(self.source.GetDefaultPrim().GetPath())
  cache=UsdGeom.XformCache();joints=[UsdPhysics.Joint(p) for p in self.source.Traverse() if p.IsA(UsdPhysics.Joint)]
  record=self.record
  self.base_path=record['base_body_path']
  self.base_initial=usd_matrix(cache.GetLocalToWorldTransform(self.source.GetPrimAtPath(self.base_path)))
  self.arm_names=record['arm_joint_names']
  self.arm=[UsdPhysics.RevoluteJoint(self.source.GetPrimAtPath(k)) for k in record['arm_joint_paths']]
  if not all(self.arm) or len(self.arm)!=6: raise ValueError('Invalid registered six-axis chain')
  last_path=record['last_arm_body_path']
  assert last_path==str(self.arm[-1].GetBody1Rel().GetTargets()[0])
  self.last_name=last_path.rsplit('/',1)[-1]
  last_world=usd_matrix(cache.GetLocalToWorldTransform(self.source.GetPrimAtPath(last_path)))
  tcp=record['tcp_definition']
  if not tcp: raise ValueError('Unresolved end-effector frame')
  definition=tcp['asset_definition']
  path=definition.removeprefix('parent_joint_frame:')
  prim=self.source.GetPrimAtPath(path)
  if not prim: raise ValueError('Missing registered TCP prim '+path)
  if tcp['type']=='parent_joint_frame' or definition.startswith('parent_joint_frame:'):
   joint=UsdPhysics.Joint(prim)
   if str(joint.GetBody0Rel().GetTargets()[0])!=last_path: raise ValueError('Incorrect TCP parent joint')
   self.last_to_tcp=frame(joint,0)
   self.tcp_definition='parent_joint_frame:'+path
  else:
   self.last_to_tcp=np.linalg.inv(last_world) @ usd_matrix(cache.GetLocalToWorldTransform(prim))
   self.tcp_definition=path
  if not np.allclose(self.last_to_tcp,tcp['last_body_to_tcp_matrix_m'],atol=3e-6,rtol=0): raise ValueError('TCP transform differs from audited registry')
  ctx=omni.usd.get_context();ctx.new_stage();self.stage=ctx.get_stage()
  UsdGeom.SetStageMetersPerUnit(self.stage,1);UsdGeom.SetStageUpAxis(self.stage,UsdGeom.Tokens.z)
  UsdGeom.Xform.Define(self.stage,'/World')
  scene=UsdPhysics.Scene.Define(self.stage,'/World/physicsScene');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
  self.stage.DefinePrim('/World/robot','Xform').GetReferences().AddReference(str(self.path))
  # Expand instance proxies in the session layer so authored collision meshes can be queried.
  while True:
   instances=[p for p in self.stage.Traverse() if p.IsInstance()]
   if not instances:break
   for p in instances:p.SetInstanceable(False)
  # Some USD assets author CollisionAPI on labelled grouping Xforms. Make its leaf meshes native query shapes.
  if self.record.get('collision_schema_overlay'):
   for leaf in self.stage.Traverse():
    if not leaf.IsA(UsdGeom.Mesh) or '/collisions/' not in str(leaf.GetPath()):continue
    node=leaf.GetParent()
    while node and not node.IsPseudoRoot() and not node.HasAPI(UsdPhysics.RigidBodyAPI):
     if node.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(node).GetCollisionEnabledAttr().Get():
      UsdPhysics.CollisionAPI.Apply(leaf).CreateCollisionEnabledAttr(True)
      UsdPhysics.MeshCollisionAPI.Apply(leaf).CreateApproximationAttr('convexHull')
      break
     node=node.GetParent()
  for p in self.stage.Traverse():
   if p.IsA(UsdPhysics.Joint) and p.GetName()=='P2_01' and self.key in ('fanuc_m900ib280','fanuc_m900ib400l'):UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
   if p.HasAPI(UsdPhysics.MeshCollisionAPI):
    UsdPhysics.MeshCollisionAPI(p).CreateApproximationAttr('convexHull')
  # A separate fixed payload body avoids repeatedly changing robot-link COM frames.
  self.payload_name='dataset_payload';payload_path='/World/robot/'+self.payload_name
  payload_initial=last_world @ self.last_to_tcp @ matrix([0,0,.05])
  payload=UsdGeom.Xform.Define(self.stage,payload_path)
  payload.AddTransformOp().Set(Gf.Matrix4d(payload_initial.T.tolist()))
  UsdPhysics.RigidBodyAPI.Apply(payload.GetPrim())
  payload_mass=UsdPhysics.MassAPI.Apply(payload.GetPrim());payload_mass.CreateMassAttr(1e-6)
  payload_mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,0));payload_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-8,1e-8,1e-8))
  fixed=UsdPhysics.FixedJoint.Define(self.stage,'/World/robot/dataset_payload_joint')
  fixed.CreateBody0Rel().SetTargets(['/World/robot'+last_path[len(self.source_root):]])
  fixed.CreateBody1Rel().SetTargets([payload_path])
  mount=self.last_to_tcp @ matrix([0,0,.05]);q=R.from_matrix(mount[:3,:3]).as_quat()
  fixed.CreateLocalPos0Attr(Gf.Vec3f(*mount[:3,3]));fixed.CreateLocalRot0Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
  fixed.CreateLocalPos1Attr(Gf.Vec3f(0,0,0));fixed.CreateLocalRot1Attr(Gf.Quatf(1))
  self.physics=get_physx_simulation_interface();self.stage_id=UsdUtils.StageCache.Get().Insert(self.stage).ToLongInt()
  self.physics.attach_stage(self.stage_id);self.physics.simulate(1/60,0);self.physics.fetch_results()
  self.sim=tensors.create_simulation_view('numpy',stage_id=self.stage_id);self.sim.set_subspace_roots('/')
  articulation=next(str(p.GetPath()) for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
  self.view=self.sim.create_articulation_view(articulation)
  self.names=list(self.view.shared_metatype.dof_names);self.links=list(self.view.shared_metatype.link_names)
  assert self.view.count==1 and self.view.shared_metatype.fixed_base
  self.ids=[self.names.index(n) for n in self.arm_names];self.last_idx=self.links.index(self.last_name)
  self.payload_idx=self.links.index(self.payload_name)
  root_prim=next(p for p in self.source.Traverse() if p.GetName()==self.links[0] and p.HasAPI(UsdPhysics.RigidBodyAPI))
  self.root_to_base=np.linalg.inv(usd_matrix(cache.GetLocalToWorldTransform(root_prim))) @ self.base_initial
  self.index=np.array([0],np.uint32);self.qfull=self.view.get_dof_positions().copy();self.qinitial=self.qfull.copy()
  self.limits=self.view.get_dof_limits()[0,self.ids].astype(float)
  self.masses=self.view.get_masses().copy();self.coms=self.view.get_coms().copy()
  self.tcp_to_payload=np.array([0,0,.05]);self.payload_body_com=(self.last_to_tcp @ [0,0,.05,1])[:3]
  self.native_calls={'state_reads':0,'jacobians':0,'gravity_queries':0,'overlap_queries':0}
  self.current_q=None;self.current_base=None
  self.collision_shapes=[];self.body_parents={};self.adjacent=set()
  for j in joints:
   a=j.GetBody0Rel().GetTargets();b=j.GetBody1Rel().GetTargets()
   if a and b:self.adjacent.add(frozenset([str(a[0]).rsplit('/',1)[-1],str(b[0]).rsplit('/',1)[-1]]))
  for p in self.stage.Traverse():
   if p.IsA(UsdGeom.Gprim) and p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
    parent=p
    while parent and not parent.IsPseudoRoot() and not parent.HasAPI(UsdPhysics.RigidBodyAPI):parent=parent.GetParent()
    if parent and not parent.IsPseudoRoot() and parent.GetName() in self.links:
     self.collision_shapes.append((str(p.GetPath()),parent.GetName(),PhysicsSchemaTools.encodeSdfPath(p.GetPath())))
  from hulls import ConvexChecks,ROOT
  asset_file=ROOT/'collision_assets'/(self.key+'.json')
  hulls=json.loads(asset_file.read_text())
  if hulls['asset_sha256']!=self.record['asset_sha256'] or hulls['link_names']!=self.links:raise ValueError('Collision asset readback mismatch')
  policy=ROOT/'tool_pair_evidence'/(self.key+'.json')
  audited_bytes=asset_file.read_bytes()+(policy.read_bytes() if policy.exists() else b'')
  self.collision_geometry_sha256=hashlib.sha256(audited_bytes).hexdigest()
  self.shape_checker=ConvexChecks(hulls)
  if self.shape_checker.wrist is not None:self.collision_geometry_sha256=hashlib.sha256(audited_bytes+self.shape_checker.wrist.sha256.encode()).hexdigest()
  print('NATIVE_READY',self.key,'dofs',len(self.names),'colliders',len(self.collision_shapes),flush=True)

 def set_state(self,q,base):
  self.qfull[0,self.ids]=np.asarray(q,np.float32);self.view.set_dof_positions(self.qfull,self.index)
  root=base @ np.linalg.inv(self.root_to_base)
  self.view.set_root_transforms(np.array([[*root[:3,3],*R.from_matrix(root[:3,:3]).as_quat()]],np.float32),self.index)
  self.sim.update_articulations_kinematic();self.current_q=np.asarray(q).copy();self.current_base=base.copy()

 def read(self,q=None,base=None):
  if q is not None:self.set_state(q,base)
  raw=self.view.get_link_transforms()[0,self.last_idx].astype(float)
  t=matrix(raw[:3],R.from_quat(raw[3:]).as_matrix()) @ self.last_to_tcp
  self.native_calls['state_reads']+=1
  return t,self.view.get_dof_positions()[0,self.ids].astype(float)

 def jacobian(self,point_body=None):
  # PhysX linear rows are at the body center of mass; shift to the requested local point.
  j=self.view.get_jacobians()[0,self.last_idx-1][:,self.ids].astype(float)
  raw=self.view.get_link_transforms()[0,self.last_idx].astype(float);rotation=R.from_quat(raw[3:]).as_matrix()
  if point_body is None:point_body=self.payload_body_com
  offset=rotation @ (point_body-self.coms[0,self.last_idx,:3])
  linear=j[:3]+np.cross(j[3:].T,offset).T
  self.native_calls['jacobians']+=1
  return linear

 def payload_torque(self,mass):
  if mass==0:return np.zeros(6)
  # Difference of two native queries; modify only a dedicated payload mass, never link COMs.
  self.view.set_masses(self.masses,self.index)
  unloaded=self.view.get_gravity_compensation_forces()[0,self.ids].astype(float).copy()
  masses=self.masses.copy();masses[0,self.payload_idx]+=mass
  self.view.set_masses(masses,self.index)
  loaded=self.view.get_gravity_compensation_forces()[0,self.ids].astype(float).copy()
  self.view.set_masses(self.masses,self.index)
  self.native_calls['gravity_queries']+=2
  return unloaded-loaded

 def collision_pairs(self):
  raw=self.view.get_link_transforms()[0].astype(float)
  transforms=np.tile(np.eye(4),(len(raw),1,1));transforms[:,:3,:3]=R.from_quat(raw[:,3:]).as_matrix();transforms[:,:3,3]=raw[:,:3]
  hits=self.shape_checker.intersection(transforms[None])[0]
  # The independent PoE route is an additional pre-screen near numerical contact.
  if not hits:
   q=self.view.get_dof_positions()[0,self.ids].astype(float)
   hits=self.shape_checker.positions(q)[0]
  self.native_calls['overlap_queries']+=len(self.collision_shapes)
  return {tuple(sorted((x,y))) for x,y,depth in hits}

 def metadata(self):
  self.set_state(np.zeros(6),np.eye(4));body_states=self.view.get_link_transforms()[0].copy()
  origins=[];axes=[];frames=[]
  for i,j in enumerate(self.arm):
   parent=str(j.GetBody0Rel().GetTargets()[0]).rsplit('/',1)[-1];p=body_states[self.links.index(parent)]
   t=matrix(p[:3],R.from_quat(p[3:]).as_matrix()) @ frame(j,0)
   axis=np.eye(3)['XYZ'.index(str(UsdPhysics.RevoluteJoint(j).GetAxisAttr().Get()))]
   origins.append(t[:3,3]);axes.append(t[:3,:3] @ axis)
   frames.append({'name':j.GetPrim().GetName(),'parent_body':str(j.GetBody0Rel().GetTargets()[0]),'child_body':str(j.GetBody1Rel().GetTargets()[0]),
       'axis_in_joint_frame':axis.tolist(),'parent_to_joint_matrix_m':frame(j,0).tolist(),'child_to_joint_matrix_m':frame(j,1).tolist()})
  distances=np.linalg.norm(np.diff(np.vstack([np.zeros(3),origins]),axis=0),axis=1)*1000
  scale_rng=np.random.default_rng(721)
  radius=0.
  for q in scale_rng.uniform(self.limits[:,0],self.limits[:,1],size=(1024,6)):
   tcp,_=self.read(q,np.eye(4));radius=max(radius,float(np.linalg.norm(tcp[:3,3])*1000))
  return {'robot_model':self.key,'display_name':self.label,'asset_path':str(self.path),'asset_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),
   'asset_pack':'Isaac 6.0 local','rated_payload_kg':self.rating,'manufacturer_robot_mass_kg':None,
   'arm_joint_names':self.arm_names,'joint_limits_deg':np.rad2deg(self.limits).tolist(),'joint_frames':frames,
   'reach_reference_mm':radius,'reach_reference_definition':'maximum native base-to-TCP radius among 1024 fixed-seed full-joint-range probes; sampled scale, not manufacturer certified reach',
   'joint_origins_at_zero_mm':(np.array(origins)*1000).tolist(),'joint_axes_at_zero':np.array(axes).tolist(),
   'joint_origin_distances_mm':distances.tolist(),'distance_definition':'native zero-joint pose: base origin to joint1, then previous joint origin to current joint origin',
   'last_body_to_tcp_matrix_m':self.last_to_tcp.tolist(),'tcp_definition':self.tcp_definition,
   'root_body_to_base_matrix_m':self.root_to_base.tolist(),'base_initial_asset_matrix_m':self.base_initial.tolist(),
   'payload_mass_levels_kg':[round(self.rating*f,10) for f in (0,.1,.25,.4,.5)],
   'native_physics_link_masses_kg':self.masses[0].tolist(),'native_physics_link_names':self.links,
   'payload_body':self.payload_name,'payload_reference_mass_kg':float(self.masses[0,self.payload_idx]),
   'auxiliary_treatment':('P2_01 disabled in session overlay; auxiliary DOFs fixed at initialized state; reduced six-axis model; incremental payload only' if self.key in ('fanuc_m900ib400l','fanuc_m900ib280') else 'non-arm gripper DOFs fixed at initialized state, if present'), 'frozen_auxiliary_dof_names':[n for i,n in enumerate(self.names) if i not in self.ids], 'frozen_auxiliary_positions_native':[float(self.qinitial[0,i]) for i,n in enumerate(self.names) if i not in self.ids]}

 def close(self):
  self.sim.invalidate();self.physics.detach_stage()
