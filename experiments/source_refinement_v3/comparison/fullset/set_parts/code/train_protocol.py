"""Train one version of the shared model on an immutable, physically split cohort."""
import argparse
from collections import defaultdict, deque
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import torch
from cohort import ROOT, PRODUCTION, digest, put, stratified
from scale import select_training_models

PROFILES=("full","scene_hidden","load_hidden","position_only","mixed","orientation_hidden")
WEIGHTS=(20,20,10,25,15,10)
BUDGETS=(8,16,32,64)


def interleave(entries, names, rng):
    """Each epoch visits each installation once, alternating brands and model variants."""
    brands=defaultdict(lambda:defaultdict(list))
    for name in names:
        r=entries[name];brands[r["brand"]][r["model"]].append(name)
    queues={}
    for brand,models in brands.items():
        pools=list(models.values());rng.shuffle(pools)
        for pool in pools:rng.shuffle(pool)
        queues[brand]=deque(pools)
    order=list(queues);rng.shuffle(order);order=deque(order)
    while order:
        brand=order.popleft();queue=queues[brand];pool=queue.popleft()
        yield pool.pop()
        if pool:queue.append(pool)
        if queue:order.append(brand)


def copy_sources(target, source):
    target.mkdir()
    for p in source.glob("*.py"):
        shutil.copy2(p,target/p.name)
    for p in ("cohort.py","train_protocol.py","losses.py","virtual_metrics.py","scale.py"):
        shutil.copy2(Path(__file__).with_name(p),target/p)
    for p in ("fast_scene.py","task_frame_adapter.py"):
        shutil.copy2(PRODUCTION/p,target/p)
    official=next((ROOT/"sources").glob("*/任务数据适配/build_tasks.py"))
    shutil.copy2(official,target/"adapter_snapshot.py")


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng=random.Random(args.seed)
    output=ROOT/"runs"/args.run
    output.mkdir(exist_ok=False)
    code=output/"code"
    copy_sources(code,args.source)
    sys.path.insert(0,str(code))
    from model import SceneModel
    from fast_scene import load_scene
    from losses import objective, parts_delta, total_objective
    from mechanism_extension import with_geometric_remainder
    cohort=json.loads(args.cohort.read_bytes())
    entries=cohort["entries"]
    physical_root=Path(cohort.get("physical_root",PRODUCTION))
    all_names=stratified(entries,"train",None,args.seed)
    candidates=select_training_models(entries,all_names,args.max_train_models,4317)
    names=candidates[:args.max_train_scenes] if args.max_train_scenes is not None else candidates
    val_names=stratified(entries,"development",args.val_scenes,20261118)
    training_ids=frozenset(names)
    if not training_ids.isdisjoint(val_names):raise ValueError("Train/development overlap")
    if not names or not val_names:raise ValueError("Empty training or development pool")
    if args.base_probability and any(not entries[name]["base_receipt_sha256"] for name in names+val_names):
        raise ValueError("This protocol requires verified base frames on each selected installation")
    put(output/"physical_splits.json",cohort)
    put(output/"consumed_pool.json",{"train":names,"development_selection":val_names})
    model_kwargs={"robust":not args.no_robust,"tangent":not args.no_tangent,"nonlinear":not args.no_nonlinear}
    if args.no_evidence:
        model_kwargs["evidence"]=False
    if args.set_baseline:
        model_kwargs={"total_only":args.total_only}
    net=SceneModel(**model_kwargs)
    keys={}
    if args.warmstart:
        ckpt=torch.load(args.warmstart,map_location="cpu",weights_only=True)
        incompat=net.load_state_dict(ckpt.get("state_dict",ckpt),strict=False)
        if incompat.unexpected_keys or any(not k.startswith(("robust_head.","robust_mix_logit","direct.","log_evidence_temperature")) for k in incompat.missing_keys):
            raise ValueError(f"Incompatible parent: {incompat}")
        keys={"newly_initialized":incompat.missing_keys}
    if args.fixed_direct:
        for par in net.direct.parameters():
            par.requires_grad_(False)
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=args.lr,weight_decay=1e-5)
    put(output/"config.json",{"arguments":{k:str(v) for k,v in vars(args).items()},"model_kwargs":model_kwargs,
        "warmstart_sha256":digest(args.warmstart) if args.warmstart else None,**keys,
        "interpreter":sys.executable,"torch":str(torch.__version__),"torch_location":torch.__file__,"cuda_build":torch.version.cuda,
        "cohort_sha256":digest(args.cohort),"source_sha256":{p.name:digest(p) for p in code.glob("*.py")},
        "train_installations":len(names),"training_models":len({entries[n]["model"] for n in names}),
        "train_raw_rows":sum(entries[n]["rows"] for n in names),"selection_installations":len(val_names)})
    train_order=iter(());start=time.monotonic();best=float("inf")
    def task_for(sid,frame,n,seed,episode,profile,extension=False,support_poses=None):
        s=load_scene(sid,frame=frame,root=physical_root)
        task=s.sample_task(n_support=n,n_query=args.queries,seed=seed,episode=episode,profile=profile,missing_rate=.5,support_poses=support_poses)
        if extension:
            task=with_geometric_remainder(task,process_seed=31771,std_mm=args.remainder_std)
        return task
    def checkpoint(file):
        tmp=output/(file+".tmp")
        torch.save({"state_dict":net.state_dict(),"model_kwargs":model_kwargs},tmp)
        os.replace(tmp,output/file)
    with (output/"events.jsonl").open("x",buffering=1) as log:
        def event(step,kind,**metrics):
            log.write(json.dumps(dict(step=step,kind=kind,elapsed_s=round(time.monotonic()-start,2),**metrics),allow_nan=False)+"\n")
        visited_rows=defaultdict(set);visited_queries=defaultdict(set);visited_conditions=defaultdict(set)
        for step in range(args.steps+1):
            if step:
                net.train()
                if (step-1)%args.scene_block==0:
                    name=next(train_order,None)
                    if name is None:
                        train_order=interleave(entries,names,rng);name=next(train_order)
                frame="actual_base" if rng.random()<args.base_probability else "scene"
                n=rng.choice(BUDGETS);profile=rng.choices(PROFILES,weights=WEIGHTS)[0]
                extension=rng.random()<args.remainder_probability
                unique_support=n
                if args.support_pair_probability and rng.random()<args.support_pair_probability:
                    unique_support=max(1,n//rng.choice((2,4)))
                if name not in training_ids or entries[name]["split"]!="train":
                    raise RuntimeError(f"Optimization requested non-training installation {name} at step {step}")
                task=task_for(name,frame,n,args.seed,step,profile,extension,unique_support if unique_support!=n else None)
                record_map=task["metadata"]["records"]
                qrows=record_map["query"]
                visited_queries[name].update(r["source_row_0based"] for r in qrows)
                visited_rows[name].update(r["source_row_0based"] for rows in record_map.values() for r in rows)
                visited_conditions[name].update(r["sample_id"].rsplit("_r",1)[0] for r in qrows)
                opt.zero_grad(set_to_none=True);pred=net(task["inputs"])
                loss=total_objective(task,pred) if args.total_only else objective(task,pred,args.part_coeff,args.completion_coeff)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
                event(step,"train",scene=name,frame=frame,profile=profile,support=n,unique_support_poses=unique_support,mechanism_extension=extension,loss=float(loss.detach()),grad_norm=float(norm))
            if step%args.validate_every==0 or step==args.steps:
                net.eval();scores=defaultdict(list);details=[]
                with torch.no_grad():
                    for j,validation_scene in enumerate(val_names):
                        for frame in (("scene","actual_base") if args.base_probability else ("scene",)):
                            for profile in ("full","position_only","mixed"):
                                # A fixed support seed gives paired masks; support count alternates across installations.
                                n=(16,64)[j%2];task=task_for(validation_scene,frame,n,731941,0,profile)
                                pred=net(task["inputs"])
                                # The checkpoint metric is identical across ablation switches.
                                if args.total_only:
                                    val=float(total_objective(task,pred))
                                    details.append(dict(scene=validation_scene,frame=frame,profile=profile,budget=n,total_objective=val))
                                    scores[entries[validation_scene]["model"]].append(val)
                                    continue
                                val=float(objective(task,pred,2.,.1))
                                pe,te=parts_delta(task,pred)
                                details.append(dict(scene=validation_scene,frame=frame,profile=profile,budget=n,
                                    position_vector_rmse_mm=float(te[:,:3].square().sum(-1).mean().sqrt()),
                                    source_rmse_mm=pe[:,:,:3].square().sum(-1).mean(0).sqrt().tolist(),
                                    source_rotvec_rmse_deg=pe[:,:,3:].square().sum(-1).mean(0).sqrt().tolist(),loss=val))
                                scores[entries[validation_scene]["model"]].append(val)
                value=sum(sum(v)/len(v) for v in scores.values())/len(scores)
                event(step,"development",model_macro_objective=value,details=details)
                checkpoint("last.pt")
                if value<best:
                    best=value;checkpoint("best.pt");put(output/"selected.json",{"step":step,"score":best})
                put(output/"training_coverage.json",{"step":step,"distinct_training_installations":len(visited_rows),
                     "distinct_training_models":len({entries[n]["model"] for n in visited_rows}),
                     "distinct_support_or_query_records":sum(map(len,visited_rows.values())),
                     "distinct_labelled_query_records":sum(map(len,visited_queries.values())),
                     "distinct_labelled_pose_mass_conditions":sum(map(len,visited_conditions.values()))})
                print(f"step {step} development {value:.6f}",flush=True)
        put(output/"finished.json",{"steps":args.steps,"best_development_objective":best,"elapsed_s":time.monotonic()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--run",required=True);p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--seed",type=int,default=71);p.add_argument("--lr",type=float,default=.00045)
    p.add_argument("--queries",type=int,default=12);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--validate-every",type=int,default=300);p.add_argument("--val-scenes",type=int,default=12)
    p.add_argument("--max-train-models",type=int)
    p.add_argument("--max-train-scenes",type=int);p.add_argument("--scene-block",type=int,default=3)
    p.add_argument("--part-coeff",type=float,default=2.);p.add_argument("--completion-coeff",type=float,default=.1)
    p.add_argument("--base-probability",type=float,default=.5);p.add_argument("--remainder-probability",type=float,default=.2);p.add_argument("--remainder-std",type=float,default=.25)
    p.add_argument("--no-robust",action="store_true");p.add_argument("--no-tangent",action="store_true");p.add_argument("--no-nonlinear",action="store_true");p.add_argument("--warmstart",type=Path)
    p.add_argument("--support-pair-probability",type=float,default=0.)
    p.add_argument("--fixed-direct",action="store_true")
    p.add_argument("--no-evidence",action="store_true")
    p.add_argument("--set-baseline",action="store_true")
    p.add_argument("--total-only",action="store_true")
    args=p.parse_args()
    if args.total_only and not args.set_baseline:
        raise ValueError("Independent total head is defined for the direct set baseline")
    run(args)
