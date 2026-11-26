"""Evaluate frozen simulation models for every requested budget, mask, frame and seed."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys, json, time
import numpy as np
import torch
from cohort import ROOT, PRODUCTION, digest, put, stratified
from virtual_metrics import score, score_total
sys.path.insert(0,str(PRODUCTION))
from fast_scene import load_scene
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
from audit.test_population import test_population
from public_certificate import certify, ordered_inputs

PROFILES = ("full","scene_hidden","load_hidden","position_only","mixed","orientation_hidden")


def freeze_config(args):
    checkpoint=args.checkpoint
    if not checkpoint and not args.method:
        raise ValueError("Provide a neural checkpoint or select a deterministic baseline")
    code=args.code or (checkpoint.parent/"code" if checkpoint else ROOT/"versions"/"v005")
    bundle={p.name:digest(p) for p in sorted(code.glob("*.py"))}
    return code, {"args":{k:str(v) for k,v in vars(args).items()}, "checkpoint_sha256":digest(checkpoint) if checkpoint else None, "baseline_sha256":digest(Path(__file__).with_name("baselines.py")) if args.method else None,
                  "bundle":bundle, "cohort_sha256":digest(args.cohort), "score_sha256":digest(Path(__file__)),
                  "metric_sha256":digest(Path(__file__).with_name("virtual_metrics.py")),
                  "interpreter":sys.executable, "torch":str(torch.__version__),
                  "adapters":{n:digest(PRODUCTION/n) for n in ("fast_scene.py","task_frame_adapter.py")}}


def evaluate(args):
    code, cfg = freeze_config(args)
    population=None
    if args.split=="test":
        if not args.freeze: raise ValueError("Select an architecture before examining held-out tests")
        freeze=json.loads(args.freeze.read_bytes())
        if freeze["public_certificate_sha256"]!=digest(Path(__file__).with_name("public_certificate.py")):raise ValueError("Changed public completion certificate")
        if verify_completed(args.checkpoint.parent)!=freeze["audit"]:
            raise ValueError("Training proof changed after registration")
        pop=freeze["population"]
        exclude=Path(pop["excluded_cohort"]) if pop["excluded_cohort"] else None
        population=test_population(json.loads(args.cohort.read_bytes()),exclude,args.max_scenes,stratified)
        if pop!=population:
            raise ValueError("Registered outer-test installation list changed")
        cfg["population"]=population
        if freeze["output"]!=str(args.output.resolve()) or any(getattr(args,k)!=v for k,v in freeze["settings"].items()):
            raise ValueError("Test output or evaluation population differs from the registered protocol")
        if freeze["score_sha256"]!=cfg["score_sha256"] or freeze["metrics_sha256"]!=cfg["metric_sha256"]:
            raise ValueError("Simulation test scorer differs from the registered code")
        if freeze["checkpoint_sha256"]!=cfg["checkpoint_sha256"] or freeze["cohort_sha256"]!=cfg["cohort_sha256"] or freeze["bundle"]!=cfg["bundle"]:
            raise ValueError("Frozen simulation test protocol differs")
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    put(args.output/"config.json",cfg)
    sys.path.insert(0,str(code))
    if args.method:
        from baselines import Conventional
        net=Conventional(args.method).eval()
    else:
        from model import SceneModel
        checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        net=SceneModel(**checkpoint.get("model_kwargs",{})).eval()
        net.load_state_dict(checkpoint.get("state_dict",checkpoint))
    cohort=json.loads(args.cohort.read_bytes())
    entries=cohort["entries"]
    names=population["evaluated_ids"] if population is not None else stratified(entries,args.split,args.max_scenes,4219)
    if not names:raise ValueError("Empty evaluation population")
    put(args.output/"evaluated_scene_ids.json",names)
    started=time.monotonic()
    with (args.output/"results.jsonl").open("x",buffering=1) as f, torch.inference_mode():
        for idx,name in enumerate(names):
            row=entries[name]
            for frame in args.frames:
                if frame=="actual_base" and not row["base_receipt_sha256"]:
                    raise ValueError("Use a cohort with frozen base views")
                scene=load_scene(name,frame=frame,root=Path(cohort.get("physical_root",PRODUCTION)))
                for n in args.budgets:
                    for seed in args.seeds:
                        for profile in args.profiles:
                            if args.region:
                                from spatial import regional_task
                                task=regional_task(scene,n,args.queries,seed,profile,args.missing_rate)
                            else:
                                task=scene.sample_task(n_support=n,n_query=args.queries,seed=seed,episode=0,
                                                   profile=profile,missing_rate=args.missing_rate)
                            if args.remainder_std:
                                from mechanism_extension import with_geometric_remainder
                                task=with_geometric_remainder(task,process_seed=44291,std_mm=args.remainder_std)
                            if args.periodic_std:
                                from unknown_shift import independent_periodic_field
                                task=independent_periodic_field(task,scale_mm=args.periodic_std)
                            pred=net(ordered_inputs(task["inputs"]))
                            if "completion" in pred:pred,_=certify(task["inputs"],pred,paired=hasattr(net,"paired_load"))
                            metrics=(score(task,pred,include_completion="completion" in pred,strict=not args.allow_legacy_completion) if "parts" in pred else score_total(task,pred))
                            m=task["metadata"]
                            metrics.update(scene=name, model=row["model"], brand=row["brand"], family=row["family"],
                                           frame=frame, profile=profile, budget=n, seed=seed,
                                           unique_support_poses=m["sampling"]["support_unique_poses"],
                                           supported_load_groups=len({r["load_group"] for r in task["inputs"]["support"]}))
                            f.write(json.dumps(metrics,allow_nan=False)+"\n")
            if (idx+1)%10==0:print(idx+1,"/",len(names),flush=True)
    summarize(args.output)
    put(args.output/"finished.json",{"scenes":len(names),"elapsed_s":time.monotonic()-started})


def summarize(path):
    buckets=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    completion=defaultdict(lambda:defaultdict(lambda:np.zeros(4)))
    count=0
    for line in (path/"results.jsonl").open():
        r=json.loads(line);count+=1
        key=f'{r["frame"]}|{r["profile"]}|{r["budget"]}'
        vals={k:r[k] for k in ("position_vector_rmse_mm","position_single_vector_rmse_mm","position_norm_p95_mm",
                               "orientation_geodesic_rmse_deg","truth_total_position_rms_mm","truth_total_angle_rms_deg","cancelling_position_error_mm") if k in r}
        vals.update({s+"."+k:v for s,metrics in r.get("sources",{}).items() for k,v in metrics.items()})
        buckets[key][r["model"]][r["scene"]].append(vals)
        for field,metrics in r.get("completion",{}).items():
            completion[key][field]+=[metrics["count"],metrics["estimated"],metrics["squared_error_sum"],metrics["numeric_unresolved"]]
    output={}
    for key,models in buckets.items():
        by_model={}
        for model,scenes in models.items():
            fields=next(iter(scenes.values()))[0].keys()
            by_model[model]={m:float(np.mean([np.mean([item[m] for item in samples]) for samples in scenes.values()])) for m in fields}
        macro={m:float(np.mean([r[m] for r in by_model.values()])) for m in next(iter(by_model.values()))}
        output[key]={"model_macro":macro,"by_model":by_model,"completion_pooled":{k:{"missing":int(n),
            "estimated":int(e),"numeric_unresolved":int(invalid),"rmse_on_estimates":float(np.sqrt(s/e)) if e>0 else None}
            for k,(n,e,s,invalid) in completion[key].items()}}
    put(path/"summary.json",{"episodes":count,"aggregation":"mean over seeds, then physical scenes, then equally weighted robot models; P95 is the mean of episode-level P95; completion is pooled over masked units","groups":output})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,required=True);p.add_argument("--checkpoint",type=Path);p.add_argument("--method",choices=("zero","gp","physical","physical_gp","robust_geometry"))
    p.add_argument("--code",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--split",choices=("development","calibration","test"),default="development")
    p.add_argument("--freeze",type=Path);p.add_argument("--max-scenes",type=int)
    p.add_argument("--profiles",nargs="+",choices=PROFILES,default=list(PROFILES))
    p.add_argument("--budgets",type=int,nargs="+",default=[8,16,32,64]);p.add_argument("--seeds",type=int,nargs="+",default=[17,29,41,53,67])
    p.add_argument("--frames",nargs="+",choices=("scene","actual_base"),default=["scene"])
    p.add_argument("--allow-legacy-completion",action="store_true",help="Record numerical values for unresolved components in older baselines")
    p.add_argument("--region",action="store_true")
    p.add_argument("--queries",type=int,default=16);p.add_argument("--missing-rate",type=float,default=.5)
    p.add_argument("--periodic-std",type=float,default=0)
    p.add_argument("--remainder-std",type=float,default=0)
    torch.set_num_threads(2)
    evaluate(p.parse_args())
