"""Compare conservative cooked-hull contact against authored triangle surfaces on eight actual assets."""
import collections,json,sys,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root));sys.path.insert(0,str(root/'v016_geometry'))
from hulls import ConvexChecks,fcl
from fast_scene import load_scene
def solid_inside(point,tri):
    vectors=tri-point;u,v,w=vectors.transpose(1,0,2);a,b,c=[np.linalg.norm(x,axis=1) for x in (u,v,w)]
    angle=2*np.arctan2(np.einsum('ij,ij->i',u,np.cross(v,w)),a*b*c+np.einsum('ij,ij->i',u,v)*c+np.einsum('ij,ij->i',v,w)*a+np.einsum('ij,ij->i',w,u)*b)
    winding=abs(angle.sum()/(4*np.pi))
    return None if .05<winding<.95 else bool(winding>=.95)
def inside_any(V,CC,F,T,tri):
    ambiguous=False
    for idx in CC:
        answer=solid_inside(V[idx]@T[:3,:3].T+T[:3,3],tri)
        if answer is True:return True
        if answer is None:ambiguous=True
    return None if ambiguous else False
def check_model(file):
    key=file.stem;eng=ConvexChecks(json.loads((root/'collision_assets'/(key+'.json')).read_text()))
    with np.load(file) as f:pieces={k:f[k] for k in f.files}
    objects={}
    for i,g in enumerate(eng.geoms):
        n=str(i)
        if 'V'+n not in pieces:continue
        V,F=pieces['V'+n],pieces['F'+n];b=fcl.BVHModel();b.beginModel(len(V),len(F));b.addSubModel(V,F);b.endModel()
        objects[i]=fcl.CollisionObject(b)
    observations=[];counter=collections.Counter();cache={}
    failures=[p for p in (root/'collision_rejected').glob('*.json') if json.loads(p.read_text())['model']==key]
    for path in failures[:4]:
        scene=load_scene(path.stem,root=root);rows=scene.raw[2];sel=(rows.mass==0)&(rows.repeat==0)
        q=np.deg2rad(rows.data[sel][:,[rows.cols[f'joint_angle_ideal_{k}_deg'] for k in range(1,7)]])
        transforms=eng.transforms(q)
        for index,tf in enumerate(transforms):
            for i,j in eng.pairs:
                if i not in objects or j not in objects:continue
                n,m=str(i),str(j);gx,gy=eng.geoms[i],eng.geoms[j]
                t1,t2=tf[gx['link_index']],tf[gy['link_index']]
                for z,s in [(i,t1),(j,t2)]:
                    t=fcl.Transform(np.ascontiguousarray(s[:3,:3]),np.ascontiguousarray(s[:3,3]));objects[z].setTransform(t);eng.objects[z].setTransform(t)
                r=fcl.CollisionResult();convex=fcl.collide(eng.objects[i],eng.objects[j],fcl.CollisionRequest(enable_contact=True),r)
                if not convex:continue
                depth=max((c.penetration_depth for c in r.contacts),default=0)
                if depth<.0001:continue
                cross=bool(fcl.collide(objects[i],objects[j],fcl.CollisionRequest(),fcl.CollisionResult()))
                if cross:label='authored_mesh_surfaces_intersect'
                elif not (pieces['closed'+n] and pieces['closed'+m]):label='hull_intersection_without_surface_crossing_open_mesh_unresolved'
                else:
                    vx,fx=pieces['V'+n],pieces['F'+n];vy,fy=pieces['V'+m],pieces['F'+m]
                    tri_x=(vx@t1[:3,:3].T+t1[:3,3])[fx];tri_y=(vy@t2[:3,:3].T+t2[:3,3])[fy]
                    inside_x=inside_any(vx,pieces['cc'+n],fx,t1,tri_y);inside_y=inside_any(vy,pieces['cc'+m],fy,t2,tri_x)
                    label='verified_conservative_hull_only' if (inside_x is False and inside_y is False) else ('authored_mesh_solid_containment' if True in (inside_x,inside_y) else 'mesh_containment_unresolved')
                if counter[label]<12:
                    observations.append(dict(scene=path.stem,pose=index+1,links=[gx['link_name'],gy['link_name']],hull_depth_mm=depth*1000,classification=label));counter[label]+=1
                if sum(counter.values())>=22:break
            if sum(counter.values())>=22:break
        if sum(counter.values())>=22:break
    return dict(counts=dict(counter),examples=observations)
reports={}
for file in sorted((root/'triangle_assets').glob('*.npz')):
    reports[file.stem]=check_model(file);print(file.stem,reports[file.stem]['counts'],flush=True)
    (root/'v019_geometry_checks/mesh_crosschecks.json').write_text(json.dumps(reports,indent=2))
