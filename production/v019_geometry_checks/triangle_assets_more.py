"""Read the authored USD collision triangle meshes into the same rigid link frame as the native collision convexes."""
import collections,json,sys,os
import numpy as np
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics
root=Path(__file__).resolve().parents[1]
reg=json.loads((root/'v006/registry.json').read_text())['models']
selected=['fanuc_cr_50f_16b','fanuc_m20_25_18d','fanuc_m20_12_23d','kawasaki_rs007l','kawasaki_rs007n','kawasaki_rs013n','kawasaki_rs025n','denso_cobotta_pro900']
for model in reg:
    key=model['key']
    if key not in selected:continue
    path=root.parent.parent/'isaac-sim-assets/Assets/Isaac/6.0/Isaac/Robots'/model['asset_relative_path']
    stage=Usd.Stage.Open(str(path));cache=UsdGeom.XformCache();spec=json.loads((root/'collision_assets'/(key+'.json')).read_text())
    arrays={}
    for i,geom in enumerate(spec['geometries']):
        if geom.get('kind'):continue
        source=geom['path'].replace('/World/robot',str(stage.GetDefaultPrim().GetPath()),1)
        p=stage.GetPrimAtPath(source);mesh=UsdGeom.Mesh(p);link=p
        while not link.HasAPI(UsdPhysics.RigidBodyAPI):link=link.GetParent()
        tf=np.linalg.inv(np.array(cache.GetLocalToWorldTransform(link)).T)@np.array(cache.GetLocalToWorldTransform(p)).T
        vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)@tf[:3,:3].T+tf[:3,3]
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),int);ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int)
        faces=[];n=0
        if (counts==3).all():faces=ids.reshape(-1,3)
        else:
            for count in counts:
                face=ids[n:n+count];faces.extend([[face[0],face[j],face[j+1]] for j in range(1,count-1)]);n+=count
        V,mapping=np.unique(np.round(vertices,10),axis=0,return_inverse=True);F=mapping[np.asarray(faces)]
        F=F[np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)>1e-15]
        edges=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
        edgecount=collections.Counter((int(min(x,y)),int(max(x,y))) for x,y in edges)
        directed=collections.Counter((int(x),int(y)) for x,y in edges)
        closed=all(x==2 for x in edgecount.values()) and all(directed[(int(x),int(y))]==directed[(int(y),int(x))] for x,y in edges)
        parent=np.arange(len(V))
        def find(a):
            while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
            return a
        for x,y in edges:parent[find(x)]=find(y)
        components=list({find(int(i)) for i in np.unique(F)})
        arrays['V'+str(i)]=V;arrays['F'+str(i)]=F;arrays['closed'+str(i)]=np.array(closed)
        arrays['cc'+str(i)]=np.asarray(components,int)
    np.savez_compressed(root/'triangle_assets'/(key+'.npz'),**arrays);print('TRI',key,flush=True)
