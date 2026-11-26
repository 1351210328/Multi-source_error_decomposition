import sys,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0,sys.argv[1])
from pxr import Usd,UsdGeom,UsdPhysics,UsdUtils,Gf
base=Path('../isaac-sim-assets/Assets/Isaac/6.0/Isaac/Robots').resolve()
h=next(Path('sources').rglob('asset_inventory.json')); inv=json.load(h.open())['assets'];hist={x['asset_relative_path'] for x in json.load(open('production/v034_reverse_workers/registry.json'))['models']}
def anchored(frame,p):
 q=frame.GetLocalRot0Attr().Get() if p==0 else frame.GetLocalRot1Attr().Get()
 t=frame.GetLocalPos0Attr().Get() if p==0 else frame.GetLocalPos1Attr().Get()
 a=np.eye(4);a[:3,:3]=R.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix();a[:3,3]=t
 return a
def geom(r):return tuple(tuple(round(float(z),5) for z in [*j['local_pos0'],*j['local_pos1'],*j['local_rot0_wxyz'],*j['local_rot1_wxyz']])+(j['axis'],) for j in r['arm_chain'])
rows=[x for x in inv if x['asset_relative_path'] in hist]
for rel in ('Fanuc/m800_60_20b/m800_60_20b.usd',):
 x=next(z for z in inv if z['asset_relative_path']==rel);s=Usd.Stage.Open(str(base/rel));c=UsdGeom.XformCache()
 def mat(p):return np.array(c.GetLocalToWorldTransform(p)).T
 def body(p):return mat(s.GetPrimAtPath(p))
 prims=list(Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()));rig={str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
 coll=defaultdict(list);child=defaultdict(list);at=defaultdict(list); ct=defaultdict(list)
 for p in prims:
  if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
   k=p
   while k and not k.IsPseudoRoot() and str(k.GetPath()) not in rig:k=k.GetParent()
   coll[str(k.GetPath())].append(str(p.GetTypeName()))
  if not p.IsA(UsdGeom.Gprim):continue
  k=p;enabled=None
  while k and not k.IsPseudoRoot() and str(k.GetPath()) not in rig:
   if k.HasAPI(UsdPhysics.CollisionAPI) and enabled is None:enabled=bool(UsdPhysics.CollisionAPI(k).GetCollisionEnabledAttr().Get())
   k=k.GetParent()
  if enabled and k and not k.IsPseudoRoot():child[str(k.GetPath())].append(str(p.GetPath()))
  if '/collisions/' in str(p.GetPath()) and k:ct[str(k.GetPath())].append(str(p.GetPath()))
 chain=x['arm_chain'];print(rel,'USD sha matches',hashlib.sha256((base/rel).read_bytes()).hexdigest()==x['asset_sha256'],'artic', x['articulation_roots'],'fixed',len(x['world_fixed_joints']),'revolute+aux',len(chain),len(x['extra_moving_joints']),'bodies',len(rig),'native collision shapes per body',[(a.rsplit('/',1)[-1],len(child[a])) for a in sorted(rig)],'geom_dup', [r['asset_relative_path'] for r in rows if geom(r)==geom(x)])
 if 'm800_60' not in rel:continue
 print('root',x['base_body_path'],'world-up',x['up_axis'],'units',x['meters_per_unit'],'W_T_base',body(x['base_body_path']).round(8).tolist())
 print('colliders',dict(coll),'collisionLeafCount',[(k,len(v)) for k,v in ct.items()])
 print('bodies mass/inertias',[(a, float(UsdPhysics.MassAPI(s.GetPrimAtPath(a)).GetMassAttr().Get()),list(UsdPhysics.MassAPI(s.GetPrimAtPath(a)).GetDiagonalInertiaAttr().Get())) for a in sorted(rig)])
 for v in chain:
  j=UsdPhysics.RevoluteJoint(s.GetPrimAtPath(v['path']));m0=body(v['body0'])@anchored(j,0);m1=body(v['body1'])@anchored(j,1);e=np.linalg.inv(m0)@m1
  print(v['name'],v['axis'],v['lower_limit'],v['upper_limit'],'joint origins gap mm',np.linalg.norm(e[:3,3])*1000,'rest angle deg',R.from_matrix(e[:3,:3]).magnitude()*180/np.pi,'axis world',np.round(m0[:3,:3]@np.eye(3)['XYZ'.index(v['axis'])],6).tolist(),'joint ctr mm',(m0[:3,3]*1000).round(3).tolist())
 print('frames',[(v['path'],body(v['path']).round(6).tolist(),v['last_body_to_tcp_matrix_m']) for v in x['tcp_candidates']])
 print('shas',x['asset_sha256'],x['arm_joint_definition_sha256']);print('layerhashes',[(str(Path(l.realPath).relative_to(base)),hashlib.sha256(Path(l.realPath).read_bytes()).hexdigest()) for l in s.GetUsedLayers() if l.realPath])
 print('support hints',[(p.GetName(),p.GetAppliedSchemas()) for p in prims if p.IsA(UsdPhysics.RevoluteJoint)])

