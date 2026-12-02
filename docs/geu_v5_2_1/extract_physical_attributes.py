"""Supplement the geometry pass with authored inertial and parameter metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def optional(prim, name):
    a=prim.GetAttribute("physics:"+name)
    if not a or not a.HasAuthoredValueOpinion():
        return None
    v=a.Get()
    if v is None:
        return None
    if name=="principalAxes":
        v=[v.GetReal(), *v.GetImaginary()]
    raw=np.asarray(v,float)
    return raw.tolist() if np.isfinite(raw).all() else None


def read(path):
    stage=Usd.Stage.Open(str(path))
    if not stage or stage.GetCompositionErrors():
        raise ValueError("Failed USD composition")
    mass_unit=UsdPhysics.GetStageKilogramsPerUnit(stage)
    length_unit=UsdGeom.GetStageMetersPerUnit(stage)
    bodies, others={},[]
    words=("repeatability","repeat_accuracy","payload","compliance","spring","stiffness","damping")
    for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        for attr in p.GetAuthoredAttributes():
            name=attr.GetName().lower()
            if any(w in name for w in words) and not name.startswith("drive:") and attr.HasAuthoredValueOpinion():
                others.append([str(p.GetPath()),attr.GetName(),str(attr.Get())])
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        values={key:optional(p,key) for key in ("mass","centerOfMass","diagonalInertia","principalAxes")}
        diagonal, quat=values["diagonalInertia"],values["principalAxes"]
        tensor=None
        if (diagonal is not None and min(diagonal)>0 and quat is not None and
                abs(float(np.linalg.norm(quat))-1.)<1e-5):
            w,x,y,z=np.asarray(quat)/np.linalg.norm(quat)
            orient=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                             [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                             [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
            tensor=(orient@np.diag(diagonal)@orient.T*mass_unit*length_unit**2).tolist()
        bodies[str(p.GetPath())]={**values,"tensor_body_at_com_kg_m2":tensor}
    return dict(bodies=bodies, other_authored_attributes=others,meters_per_unit=length_unit,
                kilograms_per_unit=mass_unit)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("assets","split","snapshot","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    import gzip
    models={m["path"]:m for m in json.load(gzip.open(a.snapshot,"rt"))["models"]}
    if hashlib.sha256(a.split.read_bytes()).hexdigest()!="50cddb8cc235ad47c026f0ea74da97e26bdeb9dca92a47dbd5828a64690d3821":
        raise ValueError("Unexpected manifest")
    with a.output.open("x",encoding="utf8") as f:
        for group in json.loads(a.split.read_bytes())["models"]:
            path=group["path"]
            expected=models[path]["audit"]
            for rel,digest in {**expected["layers"],path:expected["sha"]}.items():
                with (a.assets/rel).open("rb") as stream:
                    if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                        raise ValueError(rel)
            result=read(a.assets/path)
            print(json.dumps(dict(path=path,sha256=expected["sha"],**result),allow_nan=False,
                             separators=(",",":")),file=f,flush=True)

