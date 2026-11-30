"""Verify the two original USD passes against frozen v5/5.1 inputs, per representative."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import numpy as np

from field_cases import models, V5, ROOT
from geu_v5.mass import inspect_mass


def check():
    def load(name):
        with gzip.open(ROOT/name,"rt",encoding="utf8") as f:
            return {r["path"]:r for r in map(json.loads,f)}
    geometry=load("usd_geometry_drive.jsonl.gz")
    physical=load("usd_physical_attributes.jsonl.gz")
    stages={r["path"]:r for r in map(json.loads,(V5.parent/"geu_v5_1/stage_mass.jsonl").read_text(encoding="utf8").splitlines())}
    entries=models()
    if set(geometry)!=set(physical) or set(physical)!={g["path"] for g,m in entries}:
        raise ValueError("Asset population mismatch")
    rows=[]
    for group,m in entries:
        path=group["path"]
        mesh,props=geometry[path],physical[path]
        if mesh["root_sha256"]!=m["asset_sha256"] or props["sha256"]!=m["asset_sha256"]:
            raise ValueError("Root digest mismatch")
        originals={r["path"]:r for r in m["body_properties"]}
        if set(originals)!=set(props["bodies"]) or set(originals)!=set(mesh["bodies"]):
            raise ValueError("Moving inventory changed")
        decisions,_=inspect_mass(m,stages[path])
        count=Counter()
        for row in decisions:
            key=row["path"];raw=props["bodies"][key];old=originals[key]
            for ref,field in (("Mass","mass"),("CenterOfMass","centerOfMass"),
                              ("DiagonalInertia","diagonalInertia"),("PrincipalAxes","principalAxes")):
                a,b=old[ref],raw[field]
                if (a is None)!=(b is None) or (a is not None and not np.allclose(a,b,rtol=1e-10,atol=1e-10)):
                    raise ValueError(f"Authored value changed: {key} {ref}")
                count[field]+=int(b is not None)
            count["full_authored_inertia_frames"]+=int(raw["tensor_body_at_com_kg_m2"] is not None)
            count["mesh_count"]+=mesh["bodies"][key]["mesh_count"]
        count["verified_layers"]=mesh["verified_layers"]
        count["authored_drive_stiffness_joints"]=sum("drive:angular:physics:stiffness" in d["attributes"] for d in mesh["drives"])
        rows.append(dict(model=m["label"],path=path,root_sha256=m["asset_sha256"],body_count=len(originals),
                         **count,other_attribute_names="|".join(sorted({t[1] for t in props["other_authored_attributes"]})),status="PASS"))
    return rows


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    path=parser.parse_args().output
    records=check()
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,records[0])
        w.writeheader()
        w.writerows(records)

