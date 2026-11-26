"""Verify the E2 test parents have no training/development-selection membership in any registered warm starts."""
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STAGE=HERE.parents[1]
PROJECT=STAGE.parents[1]
sys.path.insert(0,str(STAGE))
from data.full_coverage import scene_ids,_manifest
from data.audit_passes import atomic

def read(path):
    return json.loads(path.read_bytes())

def fp(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    reg=PROJECT/"production/e2_v1/test_locked_paired.jsonl"
    test={json.loads(s)["parent_fixed_scene_id"] for s in reg.read_text().splitlines()}
    manifest=_manifest()
    base={p:{manifest[f]["parent_fixed_scene_id"] for f in scene_ids(p)} for p in ("train","development","calibration","test")}
    assert len(test)==8 and test<=base["test"] and not any(test&base[k] for k in ("train","development","calibration"))
    results={}
    roots={}
    for path in sorted((STAGE/"runs").glob("coverage_*/config.json")):
        cfg=read(path); parent=Path(cfg["arguments"]["parent_run"])
        if not parent.is_absolute():parent=PROJECT/parent
        parent=parent.resolve(strict=True)
        assert parent.is_relative_to(PROJECT)
        name=parent.name
        poolp=parent/"consumed_pool.json"
        splitp=parent/"physical_splits.json"
        pool=read(poolp)
        rows=read(splitp)["entries"]
        train={rows[f]["parent_fixed_scene_id"] for f in pool["train"]}
        dev={rows[f]["parent_fixed_scene_id"] for f in pool["development_selection"]}
        assert not test & (train|dev)
        roots[name]={"optimized_parents":len(train),"development_selection_parents":len(dev),"overlap_with_E2":0,
                     "pool_sha256":fp(poolp),"split_sha256":fp(splitp)}
        audit=cfg["parent_audit"]
        if audit["run"]!=name or audit.get("parent") is not None:
            raise ValueError("Unregistered/deeper warm-start lineage requires explicit verified link")
        results[path.parent.name]={"parent":name,"training_config_sha256":fp(path)}
    atomic(HERE/"warm_start_parent_guard.json",dict(passed=True,locked_E2_registry_sha256=fp(reg),eight_locked_fixed_parents=sorted(test),
           standard_split_intersections={k:len(v&test) for k,v in base.items()},warm_starts=roots,registered_runs=results,
           note="E2 uses the same eight historical test parents as the original E2 evaluation. Avoid interpreting the rerun as a newly acquired blind dataset."))

if __name__=="__main__":
    main()
