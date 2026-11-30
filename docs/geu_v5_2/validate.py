"""Bounded G/E/R validation through the active v5.2 observation generator."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
V5=ROOT.parent/"geu_v5"
sys.path.insert(0,str(V5))
from geu_v5.installation import FIXTURES, MODES, physical_cases, support_audit
from random_field import Field, sample
from observations import labels, recover
from representatives import load_representatives, audit_mapping


def digest(array):
    return sha256(np.asarray(array,dtype="<f8").tobytes()).hexdigest()


def bounded(output):
    fixture=json.loads((ROOT/"r_fixture.json").read_text(encoding="utf8"))
    if fixture["grade"]!="D" or fixture["scope"]!="bounded-numerical-only":
        raise ValueError("This command accepts only the bounded test fixture")
    spec=Field(fixture["kernel"],tuple(fixture["length"]),tuple(map(tuple,fixture["covariance"])))
    entries=load_representatives(V5/"split_manifest.json",V5/"evidence/usd_snapshot.json.gz")
    stages={x["path"]:x for x in map(json.loads,(ROOT.parent/"geu_v5_1/stage_mass.jsonl").read_text(encoding="utf8").splitlines())}
    old=json.loads(gzip.decompress((ROOT.parent/"geu_v5_1/bounded_metrics.json.gz").read_bytes()))
    old_hashes={(r["model"],r["index"]):r["q_sha256"] for r in old["installations"]}
    records, pools, repeats = [], [], []
    for i,name in enumerate(FIXTURES):
        (group,model),=[entry for entry in entries if entry[1]["label"]==name]
        stage=stages[group["path"]]
        if stage.get("source_sha256")!=model["audit"]["sha"]:
            raise ValueError("Stage hash does not identify the representative")
        for result in physical_cases(model,i,stage):
            if result["status"]!="PASS":
                raise ValueError(f"Physical fixture failed: {name} {result}")
            case,window,t00,g,e=(result.pop(k) for k in ("sample","limits","nominal","g","e"))
            identity=dict(global_seed=fixture["seed"],representative=group["signature"],slot=result["index"])
            r=sample(case.q,window,MODES,spec,**identity)
            truth,pose=labels(t00,g,e,r)
            y=truth["total"]
            if set(truth)!={"G","E","R","total"} or not np.array_equal(y,(g+e)[:,:,None]+r[:,None]):
                raise AssertionError("Unexpected observation equation")
            stochastic=np.broadcast_to(r[:,None],y.shape)
            assert np.array_equal(stochastic,np.repeat(stochastic[:,:1],6,axis=1))
            assert np.all(np.any(np.diff(r,axis=1)!=0,axis=(0,2)))
            np.testing.assert_allclose(recover(t00,pose),y,rtol=0,atol=1e-8)
            main,support=support_audit(case,result["index"])
            pools.extend(dict(model=name,slot=result["index"],**s) for s in main)
            repeats.extend(dict(model=name,slot=result["index"],**s) for s in support)
            qhash=digest(case.q)
            assert qhash==old_hashes[(name,result["index"])]
            error=np.max(np.abs(recover(t00,pose)-y),axis=(0,1,2))
            result.update(q_sha256=qhash,g_sha256=digest(g),e_sha256=digest(e),r_sha256=digest(r),
                          total_sha256=digest(y),rigid_reconstruction_max_mm_rad=error.tolist(),
                          observations=int(np.prod(y.shape[:-1])), r_load_shared=True,r_sweep_count=3)
            records.append(result)
            print(name, result["index"], result["observations"],flush=True)
    observations=sum(r["observations"] for r in records)
    assert observations==86400 and len(records)==12 and len({r["r_sha256"] for r in records})==12
    data=dict(grade="D",physical_qualification=False,collision_verified=False,scope="G/E/R numerical batch",
              version="5.2",fixture=fixture, observations=observations,conditions=sum(r["conditions"] for r in records),
              configurations=sum(r["configurations"] for r in records),installations=records,
              main_support_checks=len(pools),repeat_support_checks=len(repeats))
    (output/"bounded_metrics.json.gz").write_bytes(gzip.compress(json.dumps(data,indent=2).encode(),mtime=0))
    for path,rows in (("bounded_support_metrics.csv",pools),("repeat_support_fixture.csv",repeats)):
        with (output/path).open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    audit_mapping(entries,V5/"asset_mapping.csv",output/"robot_representative_mapping.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    # Prevent accidental writes over historical evidence.
    directory=args.output.resolve()
    if directory.exists():
        parser.error("Choose a new bounded output directory")
    directory.mkdir(parents=True)
    bounded(directory)

