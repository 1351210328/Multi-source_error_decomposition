"""Publish a stable manifest for each predeclared sampling plan after all artifacts pass."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import time

from verify import OUT, ROOT, PROD, STANDARD, PILOT, UNION, read, require, sha, write, now

def publish(name, records, seals):
    ordered = sorted(records)
    models = Counter()
    by_split = {}
    versions = Counter()
    rows = 0
    lines = []
    maxima = Counter()
    names = ("mean_relative_difference","scene_observed_closure_max_mm","actual_base_mean_closure_max_mm",
             "actual_base_orientation_closure_max_deg")
    for fid in ordered:
        config = records[fid]
        entry = seals[fid]
        require(config["parent_fixed_scene_id"] == entry["parent_fixed_scene_id"],"manifest parent drift")
        models[config["model_key"]] += 1
        versions[entry["version"]] += 1
        rows += entry["rows"]
        for key in names:
            maxima[key] = max(maxima[key], entry[key])
        for scheme, partition in config["parent_splits"].items():
            by_split.setdefault(scheme,Counter())[partition] += 1
        line = {k:entry[k] for k in ("physical_id","parent_fixed_scene_id","robot_model","version","rows","splits","digests")}
        line.update(brand=config["brand"],kinematic_group=config["kinematic_group"],family=config["family"])
        lines.append(json.dumps(line,separators=(",",":"),sort_keys=True))
    manifest = ("\n".join(lines)+"\n").encode()
    target = OUT / (name+".jsonl")
    tmp=target.with_suffix(".tmp")
    tmp.write_bytes(manifest)
    os.replace(tmp,target)
    return dict(scenes=len(ordered),rows=rows,models=len(models),brands=len({r["brand"] for r in records.values()}),
                families=len({r["family"] for r in records.values()}),kinematic_groups=len({r["kinematic_group"] for r in records.values()}),
                model_quotas=dict(models),partitions=by_split,versions=versions,
                full_native_replayed_conditions=1000*len(ordered),independent_counterfactual_replays=10*len(ordered),
                nominal_geometry_checks=200*len(ordered),actual_geometry_checks=1000*len(ordered),
                task_templates=6*len(ordered),maxima=maxima,manifest_sha256=sha(manifest))

def main():
    while len(list((OUT/"verified").glob("*.json"))) < len(UNION):
        time.sleep(45)
    seals = {p.stem:read(p) for p in (OUT/"verified").glob("*.json")}
    require(seals.keys()==UNION.keys(),"unexpected or missing physical ID")
    for directory in ("receipts","accepted","base_views_v2","adapter_receipts","fast_cache"):
        require({p.stem for p in (ROOT/directory).glob("*.json")}==UNION.keys(),"unexpected or missing record in "+directory)
    report={k:publish(k,v,seals) for k,v in [("standard4300",STANDARD),("pilot430",PILOT),("union4305",UNION)]}
    audit_files = [p for p in Path(__file__).parent.iterdir() if p.name.endswith(".py")]
    metadata=dict(finished_utc=now(),project="Strict native Isaac controlled dataset",plans=report,
             fixed_parent_overlap=len((STANDARD.keys()&PILOT.keys())),pilot_only=len(PILOT.keys()-STANDARD.keys()),
             code_sha256={p.name:sha(p.read_bytes()) for p in audit_files},
             plan_sha256={p.name:sha(p.read_bytes()) for p in (ROOT/"plans").glob("*.jsonl")},
             scope="Every record links the raw physical receipt, numerical data, acceptance/geometry, task and coordinate-view fingerprints. Source correctness additionally has independent native replays at ten conditions/scene. Parent scene determines the split.")
    write(OUT/"final_report.json",metadata)
    print("FROZEN",report["standard4300"]["scenes"],report["standard4300"]["rows"],report["union4305"]["rows"],flush=True)

if __name__=="__main__":
    main()
