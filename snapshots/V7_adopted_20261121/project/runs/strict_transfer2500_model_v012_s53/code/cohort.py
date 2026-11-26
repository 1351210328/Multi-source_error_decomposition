"""Freeze independent physical identities and evaluation partitions before training."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"production"/"receipts").is_dir())
PRODUCTION = ROOT/"production"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def put(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def ranking(seed, value):
    return sha256(f"{seed}|{value}".encode()).digest()


def build_cohort(protocol, brand=None, require_base=False, ids=None, eligible=None, data_root=PRODUCTION):
    """Within-model holdout, held-out geometry/family, or leave one brand out."""
    records = {}
    strict = data_root.name == "strict_v1"
    final_index = {}
    if strict:
        for line in (data_root / "dataset_index.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if rec.get("final_eligible") and rec.get("verified_collision"):
                final_index[rec["physical_id"]] = rec
    parents = set()
    for path in sorted((data_root/"receipts").glob("*.json")):
        name = path.stem
        if (ids is not None and name not in ids) or (eligible is not None and name not in eligible):
            continue
        if strict and name not in final_index:
            continue
        data = json.loads(path.read_bytes())
        plan, dataset = data["plan"], data["dataset"]
        side = data_root/"base_views_v2"/(name+".json")
        if require_base and not side.exists():
            continue
        if name != plan["physical_instance_id"] or dataset["scene_id"] != name:
            raise ValueError(f"Mismatched physical identity {name}")
        seen = plan["evaluation_splits"]["seen_model_scene_holdout"]
        if protocol == "parameter":
            split = seen
        elif protocol == "brand":
            if brand is None:
                raise ValueError("Select a held-out brand")
            if plan["brand"] == brand:
                split = "test"
            elif seen == "test":
                continue
            else:
                split = seen
        else:
            key = {"scene":"seen_model_scene_holdout", "model":"unseen_model_holdout",
                   "family":"unseen_family_holdout"}[protocol]
            split = plan["evaluation_splits"][key]
        parent = plan.get("parent_fixed_scene_id",name)
        if parent in parents:
            raise ValueError(f"Duplicate installation parent: {parent}")
        parents.add(parent)
        if strict:
            idx=final_index[name]
            if idx["parent_fixed_scene_id"]!=parent or idx["data_sha256"]!=dataset["sha256"] or idx["evaluation_splits"]!=plan["evaluation_splits"]:
                raise ValueError("Strict index and receipt differ")
        records[name] = dict(parent_fixed_scene_id=parent, accepted_full_collision_check=strict, model=plan["model_key"], brand=plan["brand"], family=plan["family"],
                             group=plan["kinematic_group"], split=split, source_split=seen,
                             csv_sha256=dataset["sha256"], rows=dataset["rows"],
                             receipt_sha256=digest(path), base_receipt_sha256=digest(side) if side.exists() else None)
    parameter_bands = {}
    if protocol == "parameter":
        import numpy as np
        by_model = defaultdict(list)
        for name,row in records.items():
            scene=json.loads((data_root/"scenes"/(name+".json")).read_bytes())
            compliance=np.asarray(scene["joint_compliance_rad_per_nm"],dtype=float)
            scale=float(np.sqrt(np.mean(compliance**2)))
            by_model[row["model"]].append((scale,name))
        for model,values in by_model.items():
            values.sort()
            if len(values)<5:
                for _,name in values:records.pop(name)
                continue
            tail=max(1,len(values)//5);boundary=values[-tail][0]
            hi=[n for v,n in values if v>=boundary]
            lo=sorted([n for v,n in values if v<boundary],key=lambda n:ranking(91713,n))
            cal=max(1,len(lo)//8);dev=cal
            for i,n in enumerate(lo):
                records[n]["split"] = "calibration" if i<cal else ("development" if i<cal+dev else "train")
            for n in hi:records[n]["split"]="test"
            parameter_bands[model]={"compliance_rms_threshold_rad_per_nm":boundary,
                "low_range_scenes":len(lo),"high_range_scenes":len(hi)}
    partitions = defaultdict(set)
    for row in records.values():
        partitions[row["split"]].add(row[{"scene":"model", "model":"group","family":"family","brand":"brand","parameter":"model"}[protocol]])
    if len(partitions["train"]) == 0 or len(partitions["test"]) == 0:
        raise ValueError("Insufficient train/test coverage")
    if protocol in ("model","family"):
        for k in (("group",) if protocol=="model" else ("group","family")):
            groups = defaultdict(set)
            for row in records.values():
                groups[row[k]].add(row["split"])
            if any(len(s) != 1 for s in groups.values()):
                raise ValueError("Group leakage across physical partitions")
    return {"protocol":protocol, "physical_root":str(data_root),"collision_audited":strict,"brand":brand, "require_base":require_base,
            "parameter_ood_bands":parameter_bands, "counts":dict(Counter(r["split"] for r in records.values())), "entries":records}


def stratified(entries, split, cap, seed):
    """Select deterministic, model-interleaved physical installations for evaluation."""
    by_model = defaultdict(list)
    for name, row in entries.items():
        if row["split"]==split:
            by_model[row["model"]].append(name)
    models = sorted(by_model, key=lambda v:ranking(seed,v))
    pools = {m:sorted(by_model[m],key=lambda v:ranking(seed,v)) for m in models}
    ordered = [pools[m][i] for i in range(max(map(len,pools.values()),default=0))
               for m in models if i<len(pools[m])]
    return ordered[:cap] if cap is not None else ordered


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",choices=("scene","model","family","brand","parameter"),required=True)
    p.add_argument("--brand")
    p.add_argument("--strict",action="store_true",help="Read only independently collision-audited accepted records")
    p.add_argument("--require-base",action="store_true")
    p.add_argument("--ids-from",type=Path)
    p.add_argument("--eligible-ids",type=Path,help="One verified physical ID per line, after collision re-audit")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    ids=None
    if a.ids_from:
        previous=json.loads(a.ids_from.read_bytes());ids=set(previous.get("entries",previous))
    eligible=set(a.eligible_ids.read_text().splitlines()) if a.eligible_ids else None
    snapshot=build_cohort(a.protocol,a.brand,a.require_base,ids,eligible,PRODUCTION/"strict_v1" if a.strict else PRODUCTION)
    snapshot["eligibility_sha256"]=digest(a.eligible_ids) if a.eligible_ids else None
    snapshot["cohort_definition_sha256"]=digest(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True);put(a.output,snapshot)
    print(snapshot["counts"],"rows",sum(r["rows"] for r in snapshot["entries"].values()))
