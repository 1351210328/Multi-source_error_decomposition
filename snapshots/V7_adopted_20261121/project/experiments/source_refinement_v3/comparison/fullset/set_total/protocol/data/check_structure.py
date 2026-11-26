"""Audit static role readiness of all installations, without evaluation labels, model or optimizer."""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
from full_coverage import BUDGETS, MANIFEST_SHA256, SPLITS, _manifest, require, scene_ids
from row_index import read_index


def inspect(fid):
    idx=read_index(fid)
    h=hashlib.sha256()
    total_support=0
    pairs=0
    for budget in BUDGETS:
        for p in (budget,budget//2):
            first,second=idx.episodes(budget,41,"position_only",support_poses=p)
            require(np.array_equal(np.sort(np.concatenate([first.query_rows,second.query_rows])),np.arange(idx.n_rows)),
                    "Role pair misses/duplicates some original rows")
            for current,other in ((first,second),(second,first)):
                require(len(current.support_rows)==len(np.unique(current.support_rows))==budget and
                        len(np.unique(idx.group_by_row[current.support_rows]))==p and
                        np.isin(current.support_rows,other.query_rows).all() and
                        not np.isin(idx.group_by_row[current.query_rows],idx.group_by_row[current.support_rows]).any(),
                        "A support row/pose condition does not respect its opposite role")
                h.update(current.plan_digest.encode())
            total_support+=2*budget
            pairs+=1
    return idx.split,fid,idx.n_rows,idx.parent,idx.raw_sha256,pairs,total_support,h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"selfcheck/structural_population.json")
    a=p.parse_args()
    ids=sorted(_manifest())
    counts=collections.defaultdict(collections.Counter)
    hh={s:hashlib.sha256() for s in SPLITS}
    parents=set()
    source_hashes=set()
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for split,fid,n,parent,raw,pairs,support,fingerprint in pool.map(inspect,ids,chunksize=16):
            require(parent not in parents and raw not in source_hashes,"Duplicate source or fixed installation in population")
            parents.add(parent)
            source_hashes.add(raw)
            counts[split].update(fixed_installations=1,physical_rows=n,validated_paired_role_plans=pairs,
                                 pairwise_supervised_query_records=n*pairs,record_budgeted_supports=support)
            hh[split].update((fid+fingerprint).encode())
    out=dict(passed=True,purpose="source/group role and frozen membership readiness, not model-consumption evidence",
             locked_evaluation_labels_decoded=False,model_evaluated=False,standard_manifest_sha256=MANIFEST_SHA256,
             seed=41,record_budgets=BUDGETS,support_pose_options="budget and budget//2",workers=a.workers,
             original_distinct_source_files=len(source_hashes),per_split=counts,role_plan_sha256={k:v.hexdigest() for k,v in hh.items()},
             elapsed_seconds=time.monotonic()-start)
    require(len(parents)==len(source_hashes)==4300 and sum(v["physical_rows"] for v in counts.values())==8599705,"Frozen population denominator mismatch")
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out["per_split"]),flush=True)


if __name__=="__main__":
    main()
