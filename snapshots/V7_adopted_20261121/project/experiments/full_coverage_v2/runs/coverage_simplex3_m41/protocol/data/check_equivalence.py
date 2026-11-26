"""Field-for-field comparison with independently parsed raw CSV and official task/coordinate adapter."""
import argparse
import collections
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from full_coverage import BUDGETS, ROOT, SPLITS, _manifest, frame_adapter, open_scene, require, scene_ids


def compare(ref, candidate, counts, path):
    if isinstance(ref, dict):
        if not isinstance(candidate, dict) or set(ref) != set(candidate):
            raise AssertionError(f"Different schema at {path}")
        for k in ref:
            compare(ref[k], candidate[k], counts, path + "." + k)
    elif isinstance(ref, (list,tuple)):
        require(isinstance(candidate,(list,tuple)) and len(ref)==len(candidate), "Different list at " + path)
        for i,(x,y) in enumerate(zip(ref,candidate)):
            compare(x,y,counts,path+"["+str(i)+"]")
    elif isinstance(ref,(float,int)) and not isinstance(ref,bool):
        require(isinstance(candidate,(float,int,np.number)) and math.isclose(ref,candidate,rel_tol=0,abs_tol=1e-12),
                "Numerical disagreement at " + path)
        counts["numeric_leaves"] += 1
        counts["max_abs_difference"] = max(counts["max_abs_difference"],abs(float(ref)-float(candidate)))
    else:
        require(ref==candidate,"Discrete field disagreement at "+path)
        counts["other_leaves"] += 1


def original_task(raw, ep, ids):
    """Recreate the selected original records through the official row-level public API."""
    cfg,model,rows,pools,load_truth=raw
    s=ep.scene
    o=s._official
    rr=random.Random(o.stable_seed("anonymous_load_tokens",s.physical_id,ep.seed,ep.n_support,ep.support_poses,ep.fold))
    masses=sorted(load_truth)
    rr.shuffle(masses)
    tokens={m:"g_"+format(rr.getrandbits(96),"024x") for m in masses}
    scene_truth=o.truth_scene(cfg)
    inputs={"scene":o.make_nominal(cfg,model), "load_groups":{}, "support":[], "query":[]}
    inputs["scene"].update({key:o.masked(val) for key,val in scene_truth.items()})
    inputs["load_groups"]={tokens[m]:{key:o.masked(val) for key,val in load_truth[m].items()} for m in masses}
    mapping={}
    sampling={}
    for name,indices in (("support",ep.support_rows),("query",ids)):
        mapping[name]=[]
        for idx in indices:
            row=rows[int(idx)]
            inputs[name].append(o.row_input(row,tokens[float(row["payload_mass_kg"])],name=="support"))
            mapping[name].append({"source_row_0based":int(idx),"sample_id":row["sample_id"],"pose_id":row["pose_id"]})
        sampling[name+"_cluster_ids"]=sorted(set(s.group_by_row[indices].tolist()))
    seed=o.stable_seed("public_masks",ep.seed,s.physical_id,ep.n_support,ep.support_poses,ep.fold,ep.profile)
    o.apply_profile(inputs,ep.profile,random.Random(seed),ep.missing_rate)
    completion={"scene":{key:o.completion(val,inputs["scene"][key]) for key,val in scene_truth.items()},
                "load_groups":{tokens[m]:{key:o.completion(val,inputs["load_groups"][tokens[m]][key])
                                            for key,val in load_truth[m].items()} for m in masses}}
    result={"inputs":inputs,"targets":{"completion":completion,"query":[o.row_target(rows[int(idx)]) for idx in ids]},
            "metadata":{"scene_id":s.physical_id,"robot_model":s.model,"split":s.split,"records":mapping,"sampling":sampling}}
    o.validate_task(result)
    return frame_adapter.adapt_task(result,s.frame,root=ROOT)


def main(output):
    table=_manifest()
    dev=scene_ids("development")
    models=("ur5","kawasaki_rs080n","fanuc_m900ib280")
    ids=[next(fid for fid in dev if table[fid]["robot_model"]==model) for model in models]
    document={"reference":"official.read_scene reads and hashes original CSV; official.validate_task, official row_input/row_target and adapt_task on assigned raw IDs",
              "split":"development","absolute_tolerance":1e-12,"relative_tolerance":0,
              "budget_records":BUDGETS,"full_query_comparison":"all rows per installation in one profile per frame; every field of 5-7 sampled query rows in other profiles",
              "installations":[]}
    total=collections.Counter()
    for fid in ids:
        sc=open_scene(fid,expected_split="development")
        o=sc._official
        raw=o.read_scene(ROOT,ROOT/"scenes"/(fid+".json"),{sc.model:sc._model})
        derived=o.pose_groups(raw[2],raw[3],.5)
        require(tuple(map(tuple,derived))==sc.groups,"Official periodic groups differ")
        stats=collections.Counter()
        for frame in ("scene","actual_base"):
            sc=open_scene(fid,frame,expected_split="development")
            for n in BUDGETS:
                for p in (n,n//2):
                    a,b=sc.episodes(n,17,"full",support_poses=p)
                    joined=np.concatenate([a.query_rows,b.query_rows])
                    require(np.array_equal(np.sort(joined),np.arange(sc.n_rows)),"Role plan does not cover raw rows exactly once")
                    for e,other in ((a,b),(b,a)):
                        require(np.isin(e.support_rows,other.query_rows).all(),"Missing opposite-fold support")
                        require(not np.isin(sc.group_by_row[e.support_rows],sc.group_by_row[e.query_rows]).any(),"Pose/near-pose overlap")
                    stats["budget_role_pairs"]+=1
            for j,profile in enumerate(o.PROFILES):
                eps=sc.episodes(16,41,profile,.5,support_poses=8)
                for ep in eps:
                    prev=None
                    blocks=np.array_split(ep.query_rows,max(1,int(np.ceil(len(ep.query_rows)/128)))) if profile=="full" else [ep.query_rows[:7],ep.query_rows[-5:][::-1]]
                    for block in blocks:
                        result=ep.task(block)
                        ref=original_task(raw,ep,block)
                        for top in ("inputs","targets"):
                            compare(ref[top],result[top],stats,top)
                        compare(ref["metadata"]["records"],result["metadata"]["records"],stats,"source_rows")
                        public=result["inputs"]
                        invariant={k:v for k,v in public.items() if k!="query"}
                        if prev is not None:
                            require(invariant==prev,"Support masking or load context changed across chunks/order")
                        prev=invariant
                        require(len(public["load_groups"])==5,"Missing anonymous groups")
                        stats["compared_blocks"]+=1
                        stats["compared_query_records"]+=len(block)
                    stats["profile_fold_frame_cases"]+=1
        document["installations"].append(dict(physical_id=fid,model=sc.model,rows=sc.n_rows,**stats))
        for k,v in stats.items():
            if k=="max_abs_difference":total[k]=max(total[k],v)
            else:total[k]+=v
    document.update(passed=True,counts=dict(total))
    output.write_text(json.dumps(document,indent=2,allow_nan=False)+"\n")
    print(json.dumps(document["counts"]),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"selfcheck/equivalence.json")
    main(p.parse_args().output)
