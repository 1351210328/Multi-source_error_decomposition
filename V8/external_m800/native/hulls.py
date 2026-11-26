"""Explicit native-cooked convex collision in an arbitrary common rigid reference."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
SHARED=Path(__file__).resolve().parents[3]/'production'
ROOT=Path(__file__).resolve().parents[1]/'qualification'
sys.path.insert(0,str(SHARED/'third_party/fcl'))
import fcl
from wrist import Wrist,MODELS

class ConvexChecks:
    def __init__(self,source):
        self.spec=source;self.links=source['link_names']
        self.zero=np.asarray(source['link_zero_transforms_m'])
        self.enabled=np.asarray(source['joint_enabled_by_link'],dtype=bool)
        self.axes=np.asarray(source['axes']);self.origins=np.asarray(source['origins_m'])
        self.geoms=source['geometries'];self.link_ix=np.array([g['link_index'] for g in self.geoms],dtype=int)
        excluded={frozenset(pair) for pair in source['adjacent']}
        policy=ROOT/'tool_pair_evidence'/(source['robot_model']+'.json')
        if policy.exists():
            allowed=json.loads(policy.read_text())['allowed']
            excluded.update(frozenset(e['bodies']) for e in allowed)
        self.pairs=[(i,j) for i,x in enumerate(self.geoms) for j,y in enumerate(self.geoms[:i])
                    if x['link_name']!=y['link_name'] and frozenset((x['link_name'],y['link_name'])) not in excluded]
        self.left=np.asarray([i for i,j in self.pairs],dtype=int);self.right=np.asarray([j for i,j in self.pairs],dtype=int)
        self.wrist=Wrist(source['robot_model'],self.geoms) if source['robot_model'] in MODELS else None
        self.objects=[];self.hulls=[];mins=[];maxs=[];local=[]
        for g in self.geoms:
            if g.get('kind')=='cylinder':
                radius,height=g['radius_m'],g['height_m'];geom=fcl.Cylinder(radius,height)
                mx=np.array([radius,radius,height/2]);mins.append(-mx);maxs.append(mx);local.append(g['geometry_local'])
            else:
                v=np.asarray(g['vertices']);mins.append(v.min(axis=0));maxs.append(v.max(axis=0))
                faces=np.array([i for face in g['faces'] for i in [len(face),*face]],dtype=np.int32)
                geom=fcl.Convex(v,len(g['faces']),faces);local.append(np.eye(4))
            self.hulls.append(geom);self.objects.append(fcl.CollisionObject(geom))
        self.geom_local=np.asarray(local);self.centre=(np.array(mins)+maxs)/2;self.half=(np.array(maxs)-mins)/2
        self.request=fcl.CollisionRequest(num_max_contacts=1,enable_contact=True)
        self.unique_masks=np.unique(self.enabled,axis=0)
    def transforms(self,qs):
        qs=np.atleast_2d(np.asarray(qs));n=len(qs);ident=np.tile(np.eye(4),(n,1,1))
        moves=[]
        for j in range(6):
            r=Rotation.from_rotvec(qs[:,j,None]*self.axes[j]).as_matrix()
            t=ident.copy();t[:,:3,:3]=r;t[:,:3,3]=(np.eye(3)-r)@self.origins[j];moves.append(t)
        result=np.empty((n,len(self.zero),4,4))
        for mask in self.unique_masks:
            select=np.all(self.enabled==mask,axis=1);prefix=ident
            for j in np.flatnonzero(mask):prefix=prefix@moves[j]
            result[:,select]=prefix[:,None]@self.zero[select]
        return result
    def intersection(self,link_transforms):
        shapes=link_transforms[:,self.link_ix]@self.geom_local
        rot=shapes[:,:,:3,:3];t=shapes[:,:,:3,3];centre=(rot@self.centre[None,:,:,None])[...,0]+t
        span=(np.abs(rot)@self.half[None,:,:,None])[...,0]
        overlap=(np.abs(centre[:,self.left]-centre[:,self.right])<=span[:,self.left]+span[:,self.right]+1e-10).all(2)
        hits=[]
        for n in range(len(overlap)):
            active=set();pairs=[]
            for column in np.flatnonzero(overlap[n]):
                a,b=self.pairs[column]
                for i in (a,b):
                    if i not in active:
                        self.objects[i].setTransform(fcl.Transform(np.ascontiguousarray(rot[n,i]),np.ascontiguousarray(t[n,i])))
                        active.add(i)
                result=fcl.CollisionResult()
                if fcl.collide(self.objects[a],self.objects[b],self.request,result):
                    if self.wrist is not None and {a,b}==set(self.wrist.ix) and not self.wrist.intersects(shapes[n]):continue
                    depth=max((float(c.penetration_depth) for c in result.contacts),default=0.)
                    pairs.append((self.geoms[a]['link_name'],self.geoms[b]['link_name'],depth))
            hits.append(pairs)
        return hits
    def positions(self,qs):return self.intersection(self.transforms(qs))
