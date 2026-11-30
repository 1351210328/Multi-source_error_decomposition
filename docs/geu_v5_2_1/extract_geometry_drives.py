"""Read composed Isaac USD meshes/drive opinions without stepping a simulation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def usd_value(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        if isinstance(v, float) and not np.isfinite(v):
            return str(v)
        return v
    return str(v)


def inspect(root, model):
    audit = model["audit"]
    path = root / model["path"]
    for rel, digest in {**audit["layers"], model["path"]: audit["sha"]}.items():
        if file_hash(root / rel) != digest:
            raise ValueError("Layer hash mismatch: " + rel)
    stage = Usd.Stage.Open(str(path))
    if not stage or stage.GetCompositionErrors():
        raise ValueError("Composition failed")
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bodies, inverse = {}, {}
    for prim in prims:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            key = str(prim.GetPath())
            x = np.array(cache.GetLocalToWorldTransform(prim))
            scale = np.linalg.svd(x[:3, :3], compute_uv=False)
            bodies[key] = dict(mesh_count=0, visual_mesh_count=0, collision_mesh_count=0,
                               bounds_m=None, visual_bounds_m=None, body_world_singular_scales=scale.tolist())
            inverse[key] = np.linalg.inv(x)
    drives, other, unowned, missing_points = [], [], 0, 0
    for prim in prims:
        if prim.IsA(UsdPhysics.Joint):
            attrs = {a.GetName():usd_value(a.Get()) for a in prim.GetAuthoredAttributes()
                     if any(word in a.GetName().lower() for word in
                            ("drive:", "stiffness", "damping", "spring", "compliance"))}
            if attrs:
                drives.append(dict(joint=str(prim.GetPath()), type=prim.GetTypeName(), attributes=attrs))
        if not prim.IsA(UsdGeom.Mesh):
            continue
        owner = prim
        collision = False
        while owner and str(owner.GetPath()) not in bodies:
            collision |= bool(owner.HasAPI(UsdPhysics.CollisionAPI))
            owner = owner.GetParent()
        if not owner:
            unowned += 1
            continue
        key = str(owner.GetPath())
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if pts is None or not len(pts):
            missing_points += 1
            continue
        transform = np.asarray(cache.GetLocalToWorldTransform(prim)) @ inverse[key]
        xyz = (np.asarray(pts, dtype=float) @ transform[:3, :3] + transform[3, :3]) * unit
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite mesh points")
        row = bodies[key]
        row["mesh_count"] += 1
        row["collision_mesh_count" if collision else "visual_mesh_count"] += 1
        for field in (["bounds_m"] if collision else ["bounds_m", "visual_bounds_m"]):
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            if row[field]:
                lo, hi = np.minimum(lo, row[field][0]), np.maximum(hi, row[field][1])
            row[field] = [lo.tolist(), hi.tolist()]
    return dict(status="PASS", meters_per_unit=unit, kilograms_per_unit=UsdPhysics.GetStageKilogramsPerUnit(stage),
                root_sha256=audit["sha"], verified_layers=len(audit["layers"]), bodies=bodies,
                drives=drives, unowned_mesh_count=unowned, empty_mesh_count=missing_points,
                openusd_version=list(Usd.GetVersion()))


def main():
    p = argparse.ArgumentParser()
    for name in ("assets", "snapshot", "split", "output"):
        p.add_argument(name, type=Path)
    args=p.parse_args()
    split_bytes=args.split.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != "50cddb8cc235ad47c026f0ea74da97e26bdeb9dca92a47dbd5828a64690d3821":
        raise ValueError("Unrecognized split manifest")
    selected=json.loads(split_bytes)["models"]
    with gzip.open(args.snapshot, "rt", encoding="utf8") as stream:
        models={m["path"]:m for m in json.load(stream)["models"]}
    with args.output.open("x", encoding="utf8") as out:
        for group in selected:
            model=models[group["path"]]
            try:
                result=inspect(args.assets, model)
            except Exception as error:
                result=dict(status="BLOCKED",reason=str(error))
            print(json.dumps(dict(path=model["path"],model=model["label"],**result),
                             allow_nan=False,separators=(",",":")),file=out,flush=True)


if __name__ == "__main__":
    main()
