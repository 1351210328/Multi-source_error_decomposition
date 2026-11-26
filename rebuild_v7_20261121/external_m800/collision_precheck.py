import sys, hashlib, json, os
from pathlib import Path
sys.path.insert(0,sys.argv[1]);sys.path.insert(0,str(Path('production/third_party/fcl').resolve()))
import fcl
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from pxr import Usd,UsdGeom,UsdPhysics,UsdUtils
root=Path('../isaac-sim-assets/Assets/Isaac/6.0/Isaac/Robots').resolve();path=root/'Fanuc/m800_60_20b/m800_60_20b.usd';s=Usd.Stage.Open(str(path));x=UsdGeom.XformCache();ps=list(Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()))
def mat(p):return np.array(x.GetLocalToWorldTransform(p)).T
model=json.load(next(Path('sources').rglob('asset_inventory.json')).open());row=next(m for m in model['assets'] if 'm800_60_20b' in m['asset_relative_path']);js=row['arm_chain'];names=[js[0]['body0']]+[j['body1'] for j in js]; M=[mat(s.GetPrimAtPath(p)) for p in names];T=mat(s.GetPrimAtPath(row['tcp_candidates'][0]['path'])); 
axis=[];origin=[]
for k,j in enumerate(js):
 q=j['local_rot0_wxyz']; axis.append(M[k][:3,:3] @ R.from_quat([*q[1:],q[0]]).apply(np.eye(3)['XYZ'.index(j['axis'])])); origin.append((M[k]@np.r_[j['local_pos0'],1])[:3])
def tf(q):
 t=np.eye(4);trans=[t.copy()]
 for i,v in enumerate(q):
  rot=R.from_rotvec(v*axis[i]).as_matrix();d=np.eye(4);d[:3,:3]=rot;d[:3,3]=(np.eye(3)-rot)@origin[i];t=t@d;trans.append(t)
 return trans
info=[];objs=[];geom=[]
for link in names:
 cols=[p for p in ps if str(p.GetPath()).startswith(link+'/') and p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()];assert len(cols)==1
 p=cols[0];src=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),dtype=np.float64);m=mat(p);v=np.ascontiguousarray(src@m[:3,:3].T+m[:3,3]);hull=ConvexHull(v);faces=[]
 for face,plane in zip(hull.simplices,hull.equations):
  a,b,c=face.tolist()
  if np.dot(np.cross(v[b]-v[a],v[c]-v[a]),plane[:3])<0:b,c=c,b
  faces.extend([3,a,b,c])
 a=fcl.Convex(v,len(hull.simplices),np.array(faces,dtype=np.int32));geom.append(a);objs.append(fcl.CollisionObject(a));info.append([link.split('/')[-1],len(src),len(hull.vertices),round(float(hull.volume),8),UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()])
def joints(q):
 transforms=tf(q);hits=[]
 for i,t in enumerate(transforms):objs[i].setTransform(fcl.Transform(np.ascontiguousarray(t[:3,:3]),np.ascontiguousarray(t[:3,3])))
 for i in range(7):
  for j in range(i+2,7):
   if fcl.collide(objs[i],objs[j],fcl.CollisionRequest(),fcl.CollisionResult()):hits.append([i,j])
 return hits
lim=np.deg2rad([[j['lower_limit'],j['upper_limit']] for j in js]);rng=np.random.default_rng(7116021);qs=rng.uniform(lim[:,0]+np.deg2rad(.1),lim[:,1]-np.deg2rad(.1),(96,6))
print('collider geometric evidence',info)
print('authored zero self intersection excluding immediate neighbors',joints(np.zeros(6)))
zero=0;ground=0;ranks=[];xx=[]
for q in qs:
 trans=tf(q);Tq=trans[-1]@T;ranks.append(np.linalg.matrix_rank(np.array([np.r_[np.cross(trans[k][:3,:3]@axis[k],Tq[:3,3]-(trans[k]@np.r_[origin[k],1])[:3]),trans[k][:3,:3]@axis[k]] for k in range(6)]).T,tol=1e-8))
 hits=joints(q);zero+=not bool(hits)
 below=(Tq[2,3]<-.62) or min((tr@m)[2,3] for tr,m in zip(trans,M))<-.635
 ground+=not bool(hits or below)
 if hits and len(xx)<6:xx.append(hits)
print('geometric 96 probe collision_clear',zero,'and above -0.65m datum margins',ground,'fullrank',sum(v==6 for v in ranks),'examples',xx)
lay,other,un=UsdUtils.ComputeAllDependencies(str(path));print('USD closure',len(lay),len(other),un)

