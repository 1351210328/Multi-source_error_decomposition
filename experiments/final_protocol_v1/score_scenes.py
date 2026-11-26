"""Score the registered shared model on fresh installations; a development rehearsal uses disjoint output storage."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/"experiments"/"v001"),str(ROOT/"experiments"/"v002_support_study"),str(ROOT/"production")]
from audit.training_partitions import verify_completed
from cohort import stratified
from fast_scene import load_scene
from support_design import SupportPanel
from inference.predict import load_model_class
from inference.observability import certify, ordered_inputs
from virtual_metrics import score, score_total
from select_model import digest,sources

STATE={}


def load_neural(name):
    folder=ROOT/"runs"/name
    checkpoint=torch.load(folder/"best.pt",weights_only=True,map_location="cpu")
    model=load_model_class(folder/"code")(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"]);return model.eval()


def initialize(spec,outpath,names,eligible_for_controls):
    torch.set_num_threads(1)
    main=load_neural(spec["run"])
    extras={label:load_neural(run) for label,run in names.items()}
    # Classical references rely on the public kinematic helper. It is pinned by
    # the candidate bundle recorded in the selection receipt.
    sys.path.insert(0,str(ROOT/"runs"/spec["run"]/"code"))
    from baselines import Conventional
    for label in ("zero","physical","gp","physical_gp","robust_geometry"):
        extras[label]=Conventional(label).eval()
    STATE.update(spec=spec,main=main,extras=extras,path=Path(outpath),control=set(eligible_for_controls))


def tasks(scene,frame,profile,n,seed,mode,inputs,metadata):
    spec=STATE["spec"];main=STATE["main"]
    models={"candidate":main}
    if scene.scene in STATE["control"]:models.update(STATE["extras"])
    out={}
    public=ordered_inputs(inputs["inputs"])
    for label,model in models.items():
        pred=model(public)
        if "completion" in pred:
            pred,_=certify(inputs["inputs"],pred,paired=hasattr(model,"paired_load"))
        out[label]=score(inputs,pred,include_completion="completion" in pred) if "parts" in pred else score_total(inputs,pred)
    return {"scene":scene.scene,"frame":frame,"layout":mode,"profile":profile,"budget":n,"seed":seed,
            "support_records":metadata["support_records"],"query_records":metadata["query_records"],
            "unique_support_poses":metadata["support_unique_poses"],"methods":out}


def evaluate_scene(sid):
    spec=STATE["spec"];out=STATE["path"]
    target=out/(sid+".jsonl");seal=out/(sid+".receipt.json")
    if seal.exists():
        stored=json.loads(seal.read_bytes())
        if stored["sha256"]!=digest(target):raise ValueError("Completed simulation result changed")
        return
    tmp=out/(sid+f".tmp.{os.getpid()}")
    count=0
    with tmp.open("x",buffering=1) as f,torch.inference_mode():
        for frame in spec["frames"]:
            scene=load_scene(sid,frame,root=ROOT/"production"/"strict_v1")
            if scene.split!=spec["split"]:raise ValueError("Unexpected simulation partition")
            for seed in spec["seeds"]:
                for n in spec["budgets"]:
                    for profile in spec["profiles"]:
                        t=scene.sample_task(n_support=n,n_query=spec["queries"],seed=seed,episode=0,profile=profile,missing_rate=.5)
                        row=tasks(scene,frame,profile,n,seed,"distinct_poses",t,t["metadata"]["sampling"])
                        f.write(json.dumps(row,allow_nan=False)+"\n");count+=1
                if sid in STATE["control"]:
                    panel=SupportPanel(scene,seed,spec["queries"])
                    for mode in spec["extra_matched_support"]:
                        t,identity=panel.make(64,2,mode)
                        metadata=dict(support_records=64,query_records=spec["queries"],support_unique_poses=identity["poses"])
                        row=tasks(scene,frame,mode,64,seed,"paired_load",t,metadata)
                        row.update(support_sha256=identity["support_sha256"],query_sha256=identity["query_sha256"])
                        f.write(json.dumps(row,allow_nan=False)+"\n");count+=1
    os.replace(tmp,target)
    with seal.open("x") as f:json.dump({"sha256":digest(target),"cases":count},f)


def summarize(out,ids,entries,filename):
    # Each metric is averaged within installation before equal weighting by model.
    across=defaultdict(lambda:defaultdict(list));comp=defaultdict(lambda:defaultdict(lambda:[0,0,0.]))
    for sid in ids:
        local=defaultdict(lambda:defaultdict(list))
        for line in (out/(sid+".jsonl")).open():
            r=json.loads(line)
            methods=dict(r["methods"])
            if "set_total" in methods:
                methods["candidate_matched"]=methods["candidate"]
            for method,m in methods.items():
                k="|".join(map(str,(method,r["layout"],r["frame"],r["profile"],r["budget"])))
                vals={s:v for s,v in m.items() if isinstance(v,(int,float)) and s!="query_count"}
                for source,metrics in m.get("sources",{}).items():vals.update({source+"."+s:v for s,v in metrics.items()})
                for s,v in vals.items():local[k][s].append(v)
                for field,v in m.get("completion",{}).items():
                    c=comp[k][field];c[0]+=v["count"];c[1]+=v["estimated"];c[2]+=v["squared_error_sum"]
        for k,fields in local.items():
            across[k][entries[sid]["model"]].append({s:float(np.mean(v)) for s,v in fields.items()})
    groups={}
    for k,models in across.items():
        avg={model:{s:float(np.mean([r[s] for r in rs])) for s in rs[0]} for model,rs in models.items()}
        macro={s:float(np.mean([v[s] for v in avg.values()])) for s in next(iter(avg.values()))}
        groups[k]={"model_macro":macro,"by_model":avg,"installations":sum(map(len,models.values())),
                   "completion_pooled":{f:{"masked":c[0],"estimated":c[1],"rmse_on_estimates":(c[2]/c[1])**.5 if c[1] else None}
                                        for f,c in comp[k].items()}}
    (out/filename).write_text(json.dumps({"aggregation":"support draws, then physical installations, then equal robot models","groups":groups},indent=2)+"\n")



def main(a):
    import fcntl
    from datetime import datetime,timezone
    start=time.monotonic()
    if a.rehearse:
        run="strict_growth_1200_v012_s41"
        manifest=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
        entries=json.loads(manifest.read_bytes())["entries"]
        ids=stratified(entries,"development",2,8172)
        spec=dict(run=run,seeds=[17],budgets=[8,64],profiles=["full","position_only"],frames=["scene","actual_base"],queries=5,
                  extra_matched_support=["hidden","known_mass"],split="development",code=sources(),fresh_ids=ids)
        # Rehearse control loading on a historically trained CLEAN direct-total
        # reference. Formal evaluation uses both independently matched-scale references.
        names={"set_total":"clean_components_direct_set_s29"}
        fresh=ids;control=ids;out=HERE/"rehearsal_005"
    else:
        path=HERE/"selected.json";spec=json.loads(path.read_bytes())
        if spec["code"]!=sources() or spec["audit"]!=verify_completed(ROOT/"runs"/spec["run"]):raise ValueError("Selection changed")
        pop=spec["virtual_test"];manifest=Path(pop["manifest"])
        if digest(manifest)!=pop["manifest_sha256"]:raise ValueError("Changed standard physical manifest")
        entries=json.loads(manifest.read_bytes())["entries"]
        if any(entries[s]["split"]!="test" for s in pop["evaluated_ids"]):raise ValueError("Non-test installation")
        fresh=pop["evaluated_ids"];ids=pop["all_planned_test_ids"];control=fresh[:spec["paired_support_scenes"]]
        spec=dict(spec,split="test")
        names=spec["matched_baselines"];out=HERE/"locked_simulation"
    for label,run_name in names.items():
        proof=verify_completed(ROOT/"runs"/run_name)
        if not a.rehearse and proof!=spec["baseline_audits"][label]:raise ValueError("Matched baseline weights changed")
    out.mkdir(exist_ok=True)
    lock=(out/"operator.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/"finished.json").exists():
        done=json.loads((out/"finished.json").read_bytes())
        if digest(out/"summary.json")!=done["summary_sha256"]:raise ValueError("Completed simulation summary changed")
        if digest(out/"summary_all_planned.json")!=done["all_planned_summary_sha256"]:raise ValueError("Changed full-panel summary")
        for sid in ids:
            seal=json.loads((out/(sid+".receipt.json")).read_bytes())
            if digest(out/(sid+".jsonl"))!=seal["sha256"]:raise ValueError("Completed installation scores changed")
        return
    receipt={"candidate":spec["run"],"split":spec["split"],"sources":sources(),"ids":ids,"fresh_ids":fresh,"control_ids":control,
             "baseline_runs":names,"spec_sha256":sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()}
    rec=out/"protocol.json"
    if rec.is_file() and json.loads(rec.read_bytes())!=receipt:raise ValueError("Cannot change an active score protocol")
    if not rec.exists():rec.write_text(json.dumps(receipt,indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,initargs=(spec,out,names,control)) as pool:
        for _ in pool.map(evaluate_scene,ids):pass
    summarize(out,ids,entries,"summary_all_planned.json")
    summarize(out,fresh,entries,"summary.json")
    done={"fresh_installations":len(fresh),"all_planned_installations":len(ids),
          "all_planned_cases":sum(json.loads((out/(s+".receipt.json")).read_bytes())["cases"] for s in ids),
          "summary_sha256":digest(out/"summary.json"),"all_planned_summary_sha256":digest(out/"summary_all_planned.json")}
    with (out/"finished.json").open("x") as f:json.dump(done,f,indent=2)
    print(datetime.now(timezone.utc).isoformat(),round(time.monotonic()-start,2),len(ids))


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("--workers",type=int,default=6);p.add_argument("--rehearse",action="store_true");main(p.parse_args())
