"""Conservative hull broadphase followed by validated closed fine-USD solids for two specific wrist pairs."""
import hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/production');sys.path.insert(0,str(ROOT/'third_party/fcl'))
import fcl
MODELS={'fanuc_m20_25_18d','fanuc_cr_50f_16b'}
class Shell:
    def __init__(self,blob,i):
        n=str(i)
        if not bool(blob['closed'+n]):raise ValueError('Fine wrist geometry must be closed and consistently wound')
        v=blob['V'+n];faces=blob['F'+n];self.tri=v[faces];self.points=v[blob['cc'+n]];self.bounds=[v.min(0),v.max(0)]
        geom=fcl.BVHModel();geom.beginModel(len(v),len(faces));geom.addSubModel(v,faces);geom.endModel()
        self.object=fcl.CollisionObject(geom)
    def contains(self,points):
        near=points[np.all((points>=self.bounds[0]-1e-9)&(points<=self.bounds[1]+1e-9),axis=1)]
        for point in near:
            u,v,w=(self.tri-point).transpose(1,0,2);a,b,c=[np.linalg.norm(x,axis=1) for x in (u,v,w)]
            numer=np.einsum('ij,ij->i',u,np.cross(v,w))
            denom=a*b*c+np.einsum('ij,ij->i',u,v)*c+np.einsum('ij,ij->i',v,w)*a+np.einsum('ij,ij->i',w,u)*b
            norm=abs(np.arctan2(numer,denom).sum()/(2*np.pi))
            if norm>.05:return True # includes uncertain winding conservatively
        return False
class Wrist:
    def __init__(self,key,geoms):
        self.ix=[next(i for i,g in enumerate(geoms) if g['link_name']==s) for s in ('J4_link','J6_link')]
        file=ROOT/'visual_wrist_assets'/(key+'.npz');self.sha256=hashlib.sha256(file.read_bytes()).hexdigest()
        with np.load(file,allow_pickle=False) as data:self.shells=[Shell(data,i) for i in self.ix]
    def intersects(self,T):
        i,j=self.ix;h,k=self.shells;r,s=T[i],T[j]
        h.object.setTransform(fcl.Transform(np.ascontiguousarray(r[:3,:3]),np.ascontiguousarray(r[:3,3])))
        k.object.setTransform(fcl.Transform(np.ascontiguousarray(s[:3,:3]),np.ascontiguousarray(s[:3,3])))
        if fcl.collide(h.object,k.object,fcl.CollisionRequest(),fcl.CollisionResult()):return True
        # Each topologically connected component needs one representative for containment after boundary exclusion.
        hp=(h.points@r[:3,:3].T+r[:3,3]-s[:3,3])@s[:3,:3]
        kp=(k.points@s[:3,:3].T+s[:3,3]-r[:3,3])@r[:3,:3]
        return h.contains(kp) or k.contains(hp)
