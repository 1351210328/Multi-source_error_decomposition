"""Fresh composed USD observations, run with an OpenUSD Python."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from hashlib import file_digest
from pxr import Usd, UsdGeom, UsdPhysics


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def inspect(root, asset, expected):
    path = root / asset
    stage = Usd.Stage.Open(str(path))
    if not stage or sha(path) != expected["sha"]:
        raise ValueError("Root USD hash differs from v5")
    errors = stage.GetCompositionErrors()
    if errors:
        raise ValueError(f"{len(errors)} USD composition errors")
    for rel,digest in expected["layers"].items():
        if not (root/rel).is_file() or sha(root/rel) != digest:
            raise ValueError(f"Composed layer hash differs: {rel}")
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    bodies = {}
    joints = []
    cache = UsdGeom.XformCache()
    for p in prims:
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        body = UsdPhysics.RigidBodyAPI(p)
        bodies[str(p.GetPath())] = dict(rigid_enabled=body.GetRigidBodyEnabledAttr().Get(),
                kinematic=body.GetKinematicEnabledAttr().Get(), collision_prims=0,
                owned_mass_opinions=[], scale=list(cache.GetLocalToWorldTransform(p).Factor()[2]))
    for p in prims:
        path = str(p.GetPath())
        if p.IsA(UsdPhysics.Joint):
            j=UsdPhysics.Joint(p)
            joints.append(dict(path=path, type=p.GetTypeName(), enabled=j.GetJointEnabledAttr().Get(),
                a=[str(x) for x in j.GetBody0Rel().GetTargets()], b=[str(x) for x in j.GetBody1Rel().GetTargets()]))
        if not (p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.MassAPI)):
            continue
        owner=p
        while owner and str(owner.GetPath()) not in bodies:
            owner=owner.GetParent()
        if not owner:
            continue
        row=bodies[str(owner.GetPath())]
        if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            row["collision_prims"]+=1
        if p != owner and p.HasAPI(UsdPhysics.MassAPI):
            api=UsdPhysics.MassAPI(p)
            fields=[name for name in ("Mass","Density","CenterOfMass")
                    if getattr(api,"Get"+name+"Attr")().HasAuthoredValueOpinion()]
            if fields:
                row["owned_mass_opinions"].append([path,fields])
    return dict(source_sha256=expected["sha"],verified_layer_count=len(expected["layers"]),
                meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                kilograms_per_unit=UsdPhysics.GetStageKilogramsPerUnit(stage),
                authored_mass_unit=stage.HasAuthoredMetadata("kilogramsPerUnit"),bodies=bodies,joints=joints)


def main():
    import gzip
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("snapshot",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    with gzip.open(args.snapshot,"rt",encoding="utf8") as f:
        models=json.load(f)["models"]
    with args.output.open("w",encoding="utf8") as f:
        for m in models:
            if m["audit"]["closed"]:
                continue
            try:
                result=inspect(args.root,m["path"],m["audit"])
            except Exception as error:
                result={"error":str(error).replace(str(args.root),"<asset-root>")}
            f.write(json.dumps({"path":m["path"],**result},ensure_ascii=True,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

