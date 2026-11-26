from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from omni.physx import get_physx_cooking_interface
from pxr import UsdGeom, UsdPhysics, PhysicsSchemaTools
from probe_robot import IsaacRobot,usd_matrix,matrix
root=Path(__file__).resolve().parent

def transforms(robot):
    raw=robot.view.get_link_transforms()[0].astype(float)
    out=np.tile(np.eye(4),(len(raw),1,1));out[:,:3,:3]=R.from_quat(raw[:,3:]).as_matrix();out[:,:3,3]=raw[:,:3]
    return out

def hulls(robot):
    cache=UsdGeom.XformCache();cooking=get_physx_cooking_interface();geoms=[]
    for path,body,_ in robot.collision_shapes:
        p=robot.stage.GetPrimAtPath(path);link=p
        while not link.HasAPI(UsdPhysics.RigidBodyAPI):link=link.GetParent()
        local=np.linalg.inv(usd_matrix(cache.GetLocalToWorldTransform(link)))@usd_matrix(cache.GetLocalToWorldTransform(p))
        if not p.IsA(UsdGeom.Mesh):
            if not p.IsA(UsdGeom.Cylinder):raise ValueError(f'Unsupported authored collider {p.GetTypeName()} {path}')
            primitive=UsdGeom.Cylinder(p);axis=primitive.GetAxisAttr().Get()
            scales=np.linalg.norm(local[:3,:3],axis=0)
            if max(scales)-min(scales)>1e-6:raise ValueError("Nonuniform cylinder scale")
            rotation=local[:3,:3]/scales
            if np.linalg.det(rotation)<0:raise ValueError("Reflected cylinder")
            align={'X':R.from_euler('y',90,degrees=True).as_matrix(),'Y':R.from_euler('x',-90,degrees=True).as_matrix(),'Z':np.eye(3)}[axis]
            transform=matrix(local[:3,3],rotation@align)
            geoms.append(dict(path=path,link_name=body,link_index=robot.links.index(body),kind='cylinder',
                 radius_m=float(primitive.GetRadiusAttr().Get()*scales[0]),height_m=float(primitive.GetHeightAttr().Get()*scales[0]),geometry_local=transform.tolist()))
            continue
        cooked=[]
        def receive(status,convexes):
            for shape in convexes:
                vertices=np.array([list(v) for v in shape.vertices],dtype=float)
                local_vertices=vertices@local[:3,:3].T+local[:3,3]
                indices=list(shape.indices)
                faces=[]
                for poly in shape.polygons:
                    poly_indices=indices[poly.index_base:poly.index_base+poly.num_vertices]
                    faces.append([int(i) for i in poly_indices])
                if len(faces)<4:raise ValueError('invalid native convex')
                # Ensure outward winding in the transformed link frame.
                centre=local_vertices.mean(0)
                for face in faces:
                    v=local_vertices[face]
                    if np.dot(np.cross(v[1]-v[0],v[2]-v[0]),v.mean(0)-centre)<0:face.reverse()
                cooked.append(dict(vertices=local_vertices.tolist(),faces=faces))
        cooking.request_convex_collision_representation(stage_id=robot.stage_id,collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
            run_asynchronously=False,on_result=receive)
        if not cooked:raise ValueError('No native cooked hulls for '+path)
        for convex in cooked:geoms.append(dict(path=path,link_name=body,link_index=robot.links.index(body),**convex))
    return geoms

def capture(model):
    key=model['key'];native=json.loads((root/'nominal_native'/(key+'.json')).read_text())
    robot=IsaacRobot(model)
    try:
        geoms=hulls(robot)
        robot.read(np.zeros(6),np.eye(4));zero=transforms(robot);J=robot.view.get_jacobians()[0].astype(float)
        enabled=np.zeros((len(robot.links),6),dtype=bool)
        for link in range(1,len(robot.links)):
            widths=np.linalg.norm(J[link-1,3:][:,robot.ids],axis=0)
            if np.max(np.minimum(np.abs(widths),np.abs(widths-1)))>5e-5:raise ValueError('Unexpected multi-DOF coupling')
            enabled[link]=widths>.5
        axes=np.asarray(native['joint_axes_at_zero']);origins=np.asarray(native['joint_origins_at_zero_mm'])/1000
        max_p=0.;max_R=0.;rng=np.random.default_rng(225805)
        for q in rng.uniform(robot.limits[:,0]+.002,robot.limits[:,1]-.002,size=(24,6)):
            robot.read(q,np.eye(4));world=transforms(robot)
            transforms_q=np.tile(np.eye(4),(len(robot.links),1,1))
            for j in range(6):
                r=R.from_rotvec(axes[j]*q[j]).as_matrix();motion=matrix((np.eye(3)-r)@origins[j],r)
                transforms_q[enabled[:,j]]=transforms_q[enabled[:,j]]@motion
            predicted=transforms_q@zero
            max_p=max(max_p,float(np.linalg.norm(predicted[:,:3,3]-world[:,:3,3],axis=1).max()*1000))
            max_R=max(max_R,float(R.from_matrix(predicted[:,:3,:3]@world[:,:3,:3].transpose(0,2,1)).magnitude().max()*180/np.pi))
        if max_p>.08 or max_R>.008:raise ValueError(f'all-link PoE disagreement {max_p=} {max_R=}')
        return dict(schema='native_cooked_colliders_linkframes_v1',robot_model=key,asset_sha256=model['asset_sha256'],
            link_names=robot.links,link_zero_transforms_m=zero.tolist(),joint_enabled_by_link=enabled.astype(int).tolist(),
            axes=axes.tolist(),origins_m=origins.tolist(),geometries=geoms,adjacent=sorted(sorted(x) for x in robot.adjacent),
            native_poses_checked=24,max_link_position_mm=max_p,max_link_orientation_deg=max_R)
    finally:robot.close()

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
