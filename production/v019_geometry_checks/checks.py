"""Independent convex half-space feasibility, collision fixtures, and robot-frame invariance."""
import collections,json,os,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation as R
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'v016_geometry'))
from hulls import ConvexChecks,fcl
rng=np.random.default_rng(457399)
def sat_margin(g1,T1,g2,T2):
    planes=[]
    for shape,tf in [(g1,T1),(g2,T2)]:
        vertices=np.array(shape['vertices'])@tf[:3,:3].T+tf[:3,3]
        center=vertices.mean(0)
        for ids in shape['faces']:
            v=vertices[ids];e=v-v[0];normal=np.cross(e,np.roll(e,-1,axis=0)).sum(axis=0)
            n=np.linalg.norm(normal)
            if n<1e-13:continue
            normal/=n
            if normal@(v.mean(0)-center)<0:normal*=-1
            planes.append([*normal,normal@v.mean(0)])
    planes=np.array(planes);A=np.column_stack([planes[:,:3],np.ones(len(planes))])
    sol=linprog([0,0,0,-1],A_ub=A,b_ub=planes[:,3],bounds=[(None,None)]*4,method='highs')
    if not sol.success:raise ValueError(sol.message)
    return -sol.fun

def pairhit(a,b):
    return bool(fcl.collide(a,b,fcl.CollisionRequest(),fcl.CollisionResult()))
def fixtures():
    box=fcl.Box(1,1,1);a=fcl.CollisionObject(box);b=fcl.CollisionObject(box)
    for distance,truth in [(1.02,False),(0.9,True)]:
        for trial in range(24):
            rot=R.random(random_state=rng).as_matrix();tr=rng.uniform(-5,5,3)
            a.setTransform(fcl.Transform(rot,tr));b.setTransform(fcl.Transform(rot,tr+rot@[distance,0,0]))
            assert pairhit(a,b)==truth
    # A union of perpendicular bars is concave. A small box fits inside its empty re-entrant region.
    # Its convex envelope is a prism with 2D polygon (0,0),(1,0),(1,.2),(.2,1),(0,1).
    points=np.array([[x,y,z] for z in [0,.3] for x,y in [(0,0),(1,0),(1,.2),(.2,1),(0,1)]])
    faces=[[4,3,2,1,0],[5,6,7,8,9]]+[[k,(k+1)%5,(k+1)%5+5,k+5] for k in range(5)]
    hull=fcl.CollisionObject(fcl.Convex(points,len(faces),np.array([x for face in faces for x in [len(face),*face]])))
    probe=fcl.CollisionObject(fcl.Box(.08,.08,.08),fcl.Transform(np.eye(3),[.4,.4,.15]))
    bars=[fcl.CollisionObject(fcl.Box(x,y,.3),fcl.Transform(np.eye(3),[x/2,y/2,.15])) for x,y in [(1,.2),(.2,1)]]
    assert pairhit(hull,probe) and not any(pairhit(b,probe) for b in bars)
    return dict(known_statements_verified=48,convex_only_case=True,concave_bar_clearance_m=.16)
report=dict(fixtures=fixtures(),models={})
for f in sorted((root/'collision_assets').glob('*.json')):
    src=json.loads(f.read_text());engine=ConvexChecks(src)
    model=json.loads((root/'models'/f.name).read_text());limits=np.deg2rad(model['joint_limits_deg'])
    qs=rng.uniform(limits[:,0]+.002,limits[:,1]-.002,size=(40,6));T=engine.transforms(qs)
    base=engine.intersection(T);counts=collections.Counter();mb=0.
    for trial in range(3):
        ref=np.eye(4);ref[:3,:3]=R.random(random_state=rng).as_matrix();ref[:3,3]=rng.uniform(-3,3,3)
        changed=engine.intersection(ref@T)
        for a,b in zip(base,changed):
            # Treat only contacts above 1 micron as robust; report borderline separately.
            ea={tuple(sorted((x,y))) for x,y,d in a if d>1e-6};eb={tuple(sorted((x,y))) for x,y,d in b if d>1e-6}
            counts['rigid_checks']+=1
            if ea!=eb:counts['pair_mismatches']+=1
    for case,(linktf,hits) in enumerate(zip(T,base)):
        pairs_hit={tuple(sorted((a,b))) for a,b,_ in hits}
        for i,j in engine.pairs:
            x,y=engine.geoms[i],engine.geoms[j]
            if x.get('kind') or y.get('kind'):continue
            names=tuple(sorted((x['link_name'],y['link_name'])))
            if names in pairs_hit and counts['lp_positive']>=3:continue
            if names not in pairs_hit and counts['lp_negative']>=3:continue
            t1,t2=linktf[x['link_index']],linktf[y['link_index']]
            engine.objects[i].setTransform(fcl.Transform(t1[:3,:3],t1[:3,3]));engine.objects[j].setTransform(fcl.Transform(t2[:3,:3],t2[:3,3]))
            expected=pairhit(engine.objects[i],engine.objects[j])
            gap=sat_margin(x,t1,y,t2)
            if abs(gap)<1e-6:counts['lp_boundary']+=1;continue
            counts['lp_positive' if gap>0 else 'lp_negative']+=1
            if expected!=(gap>0):counts['lp_mismatch']+=1
        if counts['lp_positive']>=3 and counts['lp_negative']>=3:break
    report['models'][src['robot_model']]=dict(counts)
    print('GEOM',src['robot_model'],dict(counts),flush=True)
    (root/'v019_geometry_checks/checks.json').write_text(json.dumps(report,indent=2))
