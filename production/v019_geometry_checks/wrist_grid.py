"""Cross-check a two-joint wrist grid against independent high-resolution authored visual surfaces."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'v016_geometry'));from hulls import ConvexChecks,fcl
reports={}
for f in sorted((root/'visual_wrist_assets').glob('*.npz')):
    key=f.stem;s=ConvexChecks(json.loads((root/'collision_assets'/f.name.replace('.npz','.json')).read_text()));model=json.loads((root/'models'/f.name.replace('.npz','.json')).read_text())
    limits=np.deg2rad(model['joint_limits_deg']);v=np.load(f);c=np.load(root/'triangle_assets'/f.name)
    ix=[next(i for i,e in enumerate(s.geoms) if e['link_name']==name) for name in ['J4_link','J6_link']]
    def surfaces(blob):
        obs=[]
        for i in ix:
            V,F=blob['V'+str(i)],blob['F'+str(i)];geom=fcl.BVHModel();geom.beginModel(len(V),len(F));geom.addSubModel(V,F);geom.endModel();obs.append(fcl.CollisionObject(geom))
        return obs
    visual,collision=surfaces(v),surfaces(c)
    counts={};examples=[];q=np.zeros((41*41,6));q[:,4]=np.repeat(np.linspace(limits[4,0]+.005,limits[4,1]-.005,41),41);q[:,5]=np.tile(np.linspace(limits[5,0]+.005,limits[5,1]-.005,41),41)
    world=s.transforms(q)
    for i,t in enumerate(world):
        transforms=[t[s.geoms[k]['link_index']] for k in ix]
        for z,T in enumerate(transforms):
            tt=fcl.Transform(np.ascontiguousarray(T[:3,:3]),np.ascontiguousarray(T[:3,3]))
            for o in (visual[z],collision[z],s.objects[ix[z]]):o.setTransform(tt)
        hits=[bool(fcl.collide(a,b,fcl.CollisionRequest(),fcl.CollisionResult())) for a,b in [(s.objects[ix[0]],s.objects[ix[1]]),tuple(collision),tuple(visual)]]
        pat='hull_%d_collision_surface_%d_visual_surface_%d'%tuple(hits);counts[pat]=counts.get(pat,0)+1
        if counts[pat]<=3:examples.append(dict(q5_q6_deg=np.rad2deg(q[i,4:]).tolist(),classification=pat))
    reports[key]=dict(wrist_grid=[41,41],geometry_closed_visual=[bool(v['closed'+str(i)]) for i in ix],counts=counts,examples=examples)
    (root/'v019_geometry_checks/wrist_grid.json').write_text(json.dumps(reports,indent=2));print(key,counts,flush=True)
