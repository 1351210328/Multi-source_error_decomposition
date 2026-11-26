"""Same-task multi-route comparison; replayable raw predictions and model-native target support."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
from common import ary,digest,evaluate_pair,read,truth,write
from methods import CATALOG,ROOT,SOURCES,STAGE,instantiate,load_weights
from schedule import EVAL_SEEDS,cases,episode_id,read_pair,task_key
from pairs.dataset import list_pairs

STATE={}
def canonical(o):
    return sha256(json.dumps(o,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()
def initialize(reg,which,out,preserve):
    torch.set_num_threads(1)
    for rel,h in reg["builtin_source"].items():
        if digest(ROOT/rel)!=h:raise ValueError("Comparator code changed: "+rel)
    models={}
    for key in which:
        info=reg["methods"][key]
        if info["type"]=="builtin":model=instantiate(key)
        else:
            code=ROOT/info["code_dir"];ck=ROOT/info["checkpoint"]
            if digest(ck)!=info["checkpoint_sha256"]:raise ValueError("Weight changed")
            if {p.name:digest(p) for p in code.glob("*.py")}!=info["source_files"]:raise ValueError("Model source changed")
            model=load_weights(code,ck)
        models[key]=model
    STATE.update(models=models,meta=reg["methods"],out=Path(out),preserve=preserve)
def one_variant(item):
    spec,seed=item;meta=STATE["meta"];out=STATE["out"];stem=spec["variant"]
    summary=out/"variants"/(stem+".json");proof=out/"receipts"/(stem+".json");archive=out/"predictions"/(stem+".npz")
    if proof.exists():
        done=read(proof)
        if digest(summary)!=done["scores_sha256"] or (STATE["preserve"] and digest(archive)!=done["predictions_sha256"]):raise ValueError("Existing score changed")
        return
    from inference.observability import certify
    from virtual_metrics import masked_completion
    results=[];arrays={}
    with torch.inference_mode():
        for idx,scenario in enumerate(cases([spec],seed)):
            t=read_pair(scenario);eid=episode_id(scenario)
            if t["episode_id"]!=eid:raise RuntimeError("Unexpected actual query identity")
            a,b=t["a"],t["b"];ua,ub=a["inputs"],b["inputs"]
            h1,h2=canonical(ua),canonical(ub)
            case={"episode_id":eid,"setting":scenario,"public_sha256":[h1,h2],"methods":{}}
            av,bv=truth(a),truth(b)
            if STATE["preserve"]:
                for side,obj in (("a",av),("b",bv)):
                    arrays[f"{idx}_{side}_truth_total"]=obj[0];arrays[f"{idx}_{side}_truth_parts"]=obj[1]
            ref=None;predictions={}
            for key,model in STATE["models"].items():
                info=meta[key]
                pa=model(ua);pb=model(ub)
                if key=="gp":
                    for p,u in ((pa,ua),(pb,ub)):
                        p["orientation_available"]=any(r["actual_orientation_wxyz"]["observed_mask"] for r in u["support"])
                z=evaluate_pair(a,b,pa,pb,info["sources"])
                completion={}
                if info["completion"]:
                    for task,pred in ((a,pa),(b,pb)):
                        published,_=certify(task["inputs"],pred,paired=hasattr(model,"paired_load"))
                        for k,v in masked_completion(task,published,True).items():
                            dst=completion.setdefault(k,[0,0,0.])
                            dst[0]+=int(v["count"]);dst[1]+=int(v["estimated"]);dst[2]+=float(v["squared_error_sum"])
                case["methods"][key]={"metrics":z,"completion_count_estimated_sse":completion}
                for side,obj in (("a",pa),("b",pb)):
                    if STATE["preserve"]:
                        arrays[f"{idx}_{side}_{key}_total"]=ary(obj["total"]).astype(np.float32)
                        if info["sources"]:arrays[f"{idx}_{side}_{key}_parts"]=ary(obj["parts"]).astype(np.float32)
                predictions[key]=(pa["total"],pb["total"])
            if "parent" in predictions:
                for key in predictions:
                    if not meta[key].get("fixed_parent_total"):continue
                    delta=max(float((u-v).abs().max()) for u,v in zip(predictions[key],predictions["parent"]))
                    if delta>1.e-5:raise ValueError(f"Fixed total changed: {key} {delta}")
                    case["methods"][key]["maximum_total_difference_from_parent"]=delta
            if (canonical(ua),canonical(ub))!=(h1,h2):raise ValueError("A comparator mutated public inputs")
            results.append(case)
    ck=None
    if STATE["preserve"]:
        archive.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=archive.parent,suffix=".npz",delete=False) as tmp:
            np.savez_compressed(tmp,**arrays)
        os.replace(tmp.name,archive);ck=digest(archive)
    write(summary,{"metadata":spec,"cases":results})
    write(proof,{"scores_sha256":digest(summary),"predictions_sha256":ck,"episodes":len(results)})
def main():
    cli=argparse.ArgumentParser();cli.add_argument("--registry",required=True,type=Path)
    cli.add_argument("--split",choices=("development","blind"),required=True);cli.add_argument("--workers",type=int,default=14)
    cli.add_argument("--pilot",type=int,default=0);cli.add_argument("--tag",required=True);a=cli.parse_args()
    if Path(a.tag).name!=a.tag:raise ValueError("Invalid tag")
    reg=read(a.registry);which=list(reg["methods"]);out=STAGE/"comparison/panels"/a.tag
    if a.split=="blind":
        dec=read(STAGE/"selection/locked.json")
        if a.pilot or not dec["allow_blind"] or digest(a.registry)!=dec["comparison_registry_sha256"]:raise ValueError("A fixed method registry is required")
        for k,h in dec["comparative_scoring_sha256"].items():
            if digest(Path(__file__).with_name(k))!=h:raise ValueError("A frozen scoring program has changed")
    ready=list_pairs(a.split,ready_only=True)
    if a.pilot: ready=sorted(ready,key=lambda s:s["variant"])[:a.pilot]
    else:
        pop=STAGE/"pairs"/f"population_{a.split}.json"
        if not pop.is_file() or set(read(pop)["accepted_ids"])!={s["variant"] for s in ready}:raise ValueError("Population not sealed")
    if not ready:raise ValueError("No usable pairs")
    out.mkdir(parents=True,exist_ok=True);seed=EVAL_SEEDS[a.split]
    proto={"split":a.split,"tag":a.tag,"pilot":a.pilot,"seed":seed,"registry_sha256":digest(a.registry),
        "source_sha256":{p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name("methods.py"),Path(__file__).with_name("common.py"),Path(__file__).with_name("schedule.py"),STAGE/"pairs/dataset.py")},
        "variants":sorted(i["variant"] for i in ready),"included_methods":which}
    with (out/"operator.lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proto_file=out/"protocol.json"
        if proto_file.exists() and read(proto_file)!=proto:raise ValueError("Frozen scoring protocol changed")
        if not proto_file.exists():write(proto_file,proto)
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("fork"),initializer=initialize,initargs=(reg,which,str(out),True)) as workers:
            list(workers.map(one_variant,[(s,seed) for s in ready]))
        hashes={v:digest(out/"receipts"/(v+".json")) for v in proto["variants"]}
        write(out/"finished.json",{"protocol_sha256":digest(proto_file),"scored_variants":len(hashes),"parents":len({x["parent"] for x in ready}),
              "scored_pairs":len(hashes)*12,"receipts":hashes,"registered_methods":which})
    print(a.tag,len(ready),len(which),flush=True)
if __name__=="__main__":main()

