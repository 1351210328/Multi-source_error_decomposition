"""Audit pose separation, nested support and query identity on actual source data for all budgets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from world_budget import BUDGETS, HERE, LAYOUTS, open_world, scene_ids, episodes

def digest(v):
    return hashlib.sha256(np.asarray(v,dtype="<i4").tobytes()).hexdigest()

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def check(job):
    sid,split,materialize=job
    scene=open_world(sid,expected_split=split)
    fold_rows=[None,None]
    sizes={};reference={}
    for profile in ("mixed",):
        for mode in LAYOUTS:
            previous=[[],[]]
            independent=[]
            for budget in BUDGETS:
                poses=[]
                for fold,ep in enumerate(episodes(scene,budget,915731,profile,mode)):
                    sr=ep.support_rows;qr=ep.query_rows
                    assert len(np.unique(sr))==len(sr)==budget
                    assert len(np.unique(qr))==len(qr)
                    assert not (set(scene.group_by_row[sr])&set(scene.group_by_row[qr]))
                    assert sr[:len(previous[fold])].tolist()==previous[fold]
                    previous[fold]=sr.tolist()
                    if fold_rows[fold] is None:fold_rows[fold]=qr
                    else:assert np.array_equal(qr,fold_rows[fold])
                    poses.append(len(np.unique(scene._rows.pose[sr])))
                    if materialize:
                        t=ep.task(qr[:5]);u=t["inputs"];m=t["metadata"]
                        assert u["scene"]["coordinate_system"]["output_frame"]=="scene"
                        assert len(u["support"])==budget and len(u["query"])==5
                        assert [z["source_row_0based"] for z in m["records"]["support"]]==sr.tolist()
                        assert [z["source_row_0based"] for z in m["records"]["query"]]==qr[:5].tolist()
                        for x in u["query"]:
                            assert set(x)=={"command_joint_deg","target_pose","load_group"}
                        for row,raw in zip(u["support"],sr):
                            k=(fold,int(raw));value=canonical(row)
                            assert reference.setdefault(k,value)==value
                        for k,v in (("query",u["query"]),("load",u["load_groups"]),("scene",u["scene"]),("truth",t["targets"]["query"])):
                            v=canonical(v);assert reference.setdefault((fold,k),v)==v
                sizes[f"{mode}/{budget}"]=poses
    a,b=fold_rows
    assert np.array_equal(np.sort(np.r_[a,b]),np.arange(scene.n_rows))
    return dict(sid=sid,model=scene.model,split=split,rows=scene.n_rows,groups=len(scene.groups),
                query_hashes=list(map(digest,fold_rows)),support_unique_poses=sizes,materialized=materialize)

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=12);p.add_argument("--quick",action="store_true");args=p.parse_args()
    dest=HERE/("smoke" if args.quick else "audit");dest.mkdir(exist_ok=True)
    jobs=[]
    for split in ("train","development","calibration","test"):
        names=sorted(scene_ids(split))
        for j,sid in enumerate(names[:1] if args.quick else names):
            jobs.append((sid,split,j%75==0))
    done=dest/"receipt.json"
    if done.is_file():
        old=json.loads(done.read_bytes());assert old["programs"]==programs()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:results=list(ex.map(check,jobs,chunksize=3))
    idhash=hashlib.sha256(canonical(results).encode()).hexdigest()
    (dest/"per_scene.json").write_text(json.dumps(results,separators=(",",":")))
    info=dict(world_only=True,programs=programs(),split_counts=dict(Counter(x["split"] for x in results)),
        physical_rows=sum(x["rows"] for x in results),unique_scenes=len(results),
        query_coverage="each distinct row exactly once across two folds per budget and layout",
        support_budgets=BUDGETS,compared_layouts=LAYOUTS,materialized=len([x for x in results if x["materialized"]]),
        matched_row_query_and_mask_check=True,canonical_hash=idhash,seed=915731)
    done.write_text(json.dumps(info,indent=2));print(info,flush=True)

def programs():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/"world_budget.py",HERE.parent/"data/world_data.py")}

if __name__=="__main__":main()

