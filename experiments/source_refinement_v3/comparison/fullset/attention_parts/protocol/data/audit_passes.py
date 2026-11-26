"""Audit explicitly named, completed training/evaluation ledgers. Does not import or execute any neural network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
if __package__:
    from .coverage import audit
    from .full_coverage import MANIFEST_SHA256, PROJECT, SPLITS, _manifest, require, scene_ids
else:
    from coverage import audit
    from full_coverage import MANIFEST_SHA256, PROJECT, SPLITS, _manifest, require, scene_ids


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".partial."+str(os.getpid()))
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    os.replace(temp,path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec",type=Path,help="JSON with a passes list: name, directory (relative to project), split, and frames")
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--require-all-splits",action="store_true")
    args=p.parse_args()
    plans=json.loads(args.spec.read_text())["passes"]
    names=set()
    paths=set()
    partitions=set()
    results=[]
    require(isinstance(plans,list) and plans,"Specify one or more completed ledgers")
    for item in plans:
        name=item["name"]
        require(isinstance(name,str) and name not in {".","..","summary"} and Path(name).name==name and name and name not in names,
                "Output pass names must be distinct path components")
        directory=(PROJECT/item["directory"]).resolve()
        require(directory.is_relative_to(PROJECT) and directory not in paths,"A pass directory must be unique inside this project")
        names.add(name)
        paths.add(directory)
        split=item["split"]
        frame=item.get("frames","either")
        report=audit(directory,split,frame,workers=args.workers)
        path=args.output/(name+".json")
        fingerprint=atomic(path,report)
        results.append({"name":name,"report":path.name,"sha256":fingerprint,
                        "source_ledger":str(directory.relative_to(PROJECT)),"split":split,
                        "frames":frame,"passed":report["passed"],"source_rows":report["distinct_physical_query_rows"]})
        if report["passed"]:
            partitions.add(split)
    unique_rows=sum(sum(_manifest()[fid]["rows"] for fid in scene_ids(s)) for s in partitions)
    have_all=partitions==set(SPLITS)
    passed=all(x["passed"] for x in results) and (have_all or not args.require_all_splits)
    summary=dict(passed=passed,standard_manifest_sha256=MANIFEST_SHA256,
                 input_spec_sha256=hashlib.sha256(args.spec.read_bytes()).hexdigest(),passes=results,
                 all_four_partitions_observed=have_all,distinct_original_rows_in_completely_covered_splits=unique_rows,
                 distinct_installations_in_completely_covered_splits=sum(len(scene_ids(s)) for s in partitions),
                 scope="actual role coverage; repeated frames, epochs and models are not extra physical records")
    atomic(args.output/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return 0 if passed else 2

if __name__=="__main__":
    raise SystemExit(main())
