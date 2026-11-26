"""Synchronous installation-balanced full-row training; all optimizer steps have actual query ledgers."""
import argparse
from datetime import datetime,timedelta,timezone
import fcntl
import math
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"experiments/full_coverage_v2"))
from common import ROOT,STAGE,COHORT,MILESTONE,data_api,digest,model_class,read,schedule,seed_of,write

def torchsave(path,obj):
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
    torch.save(obj,tmp);os.replace(tmp,path)


def prepare(args,out):
    if (out/"config.json").exists():
        cfg=read(out/"config.json")
        for f,h in cfg["snapshot"].items():
            if digest(out/f)!=h:raise ValueError("Changed training snapshot: "+f)
        if cfg["arguments"]!=vars(args):raise ValueError("Cannot change an existing training run")
        return cfg
    source=Path(args.source).resolve()
    parent=Path(args.parent).resolve();parent_run=Path(args.parent_run).resolve()
    cohort=read(COHORT)["entries"];prior=read(parent_run/"consumed_pool.json")["train"]
    if any(k not in cohort or cohort[k]["split"]!="train" for k in prior):
        raise ValueError("Parent training contained a held-out installation")
    if digest(parent)!=digest(parent_run/"best.pt"):raise ValueError("Parent training proof/weight mismatch")
    sys.path.insert(0,str(ROOT))
    from audit.training_partitions import verify_completed
    proof=verify_completed(parent_run)
    if proof["weights_sha256"]["best.pt"]!=digest(parent):raise ValueError("Unverified training lineage")
    out.mkdir(parents=True,exist_ok=True)
    (out/"code").mkdir(exist_ok=True);(out/"protocol/data").mkdir(parents=True,exist_ok=True)
    for p in source.glob("*.py"):shutil.copy2(p,out/"code"/p.name)
    for p in (Path(__file__).resolve(),STAGE/"common.py",ROOT/"experiments/v001/losses.py",STAGE/"PROTOCOL.md",STAGE/"real_selection_rule.md"):
        shutil.copy2(p,out/"protocol"/p.name)
    for p in (STAGE/"data").glob("*.py"):shutil.copy2(p,out/"protocol/data"/p.name)
    shutil.copy2(parent,out/"parent.pt")
    snapshot={str(p.relative_to(out)):digest(p) for folder in ("code","protocol") for p in sorted((out/folder).rglob("*")) if p.is_file()}
    cfg={"arguments":vars(args),"source_during_build":str(source),"parent_audit":proof,"parent_train_scenes":len(prior),
         "parent_sha256":digest(parent),"cohort_sha256":digest(COHORT),"snapshot":snapshot,"created_utc":datetime.now(timezone.utc).isoformat(),
         "interpreter":sys.executable,"torch":str(torch.__version__),"trainable_scope":"all parameters of the set comparator",
         "optimizer":"AdamW, cosine decay to 0.25 times initial learning rate, global gradient norm clipped to 3",
         "loss":"equal installations within the synchronized batch; within each installation, simultaneous contributions of complementary folds weighted by query count per gradient window"}
    write(out/"config.json",cfg);return cfg


def average_gradients(parameters,world,active):
    flat=torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).flatten() for p in parameters])
    present=torch.tensor([p.grad is not None for p in parameters],dtype=torch.int32)
    if world>1:dist.all_reduce(flat);dist.all_reduce(present)
    flat.div_(active);at=0
    for p,used in zip(parameters,present.tolist()):
        if used:p.grad=flat[at:at+p.numel()].view_as(p)
        else:p.grad=None
        at+=p.numel()


def worker(rank,world,outpath,init_method):
    out=Path(outpath);cfg=read(out/"config.json");a=cfg["arguments"]
    torch.set_num_threads(1);torch.manual_seed(a["seed"])
    if world>1:dist.init_process_group("gloo",rank=rank,world_size=world,init_method=init_method,timeout=timedelta(minutes=18))
    try:
        fc,Ledger=data_api(out)
        from losses import objective,total_objective
        ck=torch.load(out/"parent.pt",map_location="cpu",weights_only=True)
        kwargs=dict(ck["model_kwargs"]);kwargs.update(a["model_options"])
        model=model_class(out/"code")(**kwargs)
        inc=model.load_state_dict(ck["state_dict"],strict=False)
        if inc.unexpected_keys or any(not k.startswith(("fusion.","local.","selection.","adaptation.","block_prior.","nested_gate.")) for k in inc.missing_keys):
            raise ValueError(f"Incompatible parent {inc}")
        if hasattr(model,"direct"):model.direct.requires_grad_(False)
        params=[p for p in model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=a["lr"],weight_decay=1.e-5)
        resume=out/"training_state.pt";start_group=0
        if resume.exists():
            saved=torch.load(resume,weights_only=True,map_location="cpu")
            model.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"]);start_group=saved["next_group"]
        names=sorted(fc.scene_ids("train"))
        if a["pilot_scenes"]:names=names[:a["pilot_scenes"]]
        n_groups=math.ceil(len(names)/world);windows=a["windows"];allsteps=n_groups*windows*a["epochs"]
        model.train();t0=time.monotonic()
        if rank==0:
            write(out/"dimensions.json",{"parameters":sum(x.numel() for x in model.parameters()),"trainable":sum(x.numel() for x in params),"new":inc.missing_keys,"eligible_training_installations":len(names),"world":world})
        for epoch in range(a["epochs"]):
            if start_group>=(epoch+1)*n_groups:continue
            ordered=sorted(names,key=lambda v:seed_of("training-order",a["seed"],epoch,v))
            with Ledger(out/f"coverage/epoch_{epoch+1}",f"rank_{rank}") as ledger:
                for g in range(max(0,start_group-epoch*n_groups),n_groups):
                    global_group=epoch*n_groups+g
                    batch=ordered[g*world:(g+1)*world];active=len(batch);fid=batch[rank] if rank<active else None
                    if fid:
                        frame,profile,budget,poses,episode_seed=schedule(fid,epoch,a["seed"])
                        scene=fc.open_scene(fid,frame,expected_split="train")
                        episodes=scene.episodes(budget,episode_seed,profile,support_poses=poses)
                        groups=[np.array_split(ep.query_rows,windows) for ep in episodes]
                        seen=np.zeros(scene.n_rows,dtype=np.int8)
                    metrics=[]
                    for w in range(windows):
                        idx=global_group*windows+w
                        lr=a["lr"]*(.25+.75*(1+math.cos(math.pi*idx/max(1,allsteps-1)))/2)
                        for group in opt.param_groups:group["lr"]=lr
                        opt.zero_grad(set_to_none=True);pending=[];local_loss=0.;rows_done=0
                        if fid:
                            weight=sum(len(z[w]) for z in groups)
                            if weight<1:raise ValueError("Empty optimizer window")
                            for ep,idslist in zip(episodes,groups):
                                ids=idslist[w]
                                for pos in range(0,len(ids),a["chunk"]):
                                    ids0=ids[pos:pos+a["chunk"]];task=ep.task(ids0)
                                    actual=np.array([r["source_row_0based"] for r in task["metadata"]["records"]["query"]],dtype=np.int32)
                                    if not np.array_equal(actual,ids0):raise ValueError("Physical source map differs")
                                    pred=model(task["inputs"])
                                    if pred["total"].shape!=(len(actual),6) or not torch.isfinite(pred.get("parts",pred["total"])).all():raise ValueError("Invalid prediction")
                                    loss=total_objective(task,pred) if model.total_only else objective(task,pred,2.,.1)
                                    if not torch.isfinite(loss):raise FloatingPointError(f"{fid} {ep.fold} {loss.item()}")
                                    (loss*(len(actual)/weight)).backward()
                                    local_loss+=float(loss.detach())*len(actual)/weight;rows_done+=len(actual)
                                    pending.append((ep,actual,f"{fid}.{epoch+1}.{g}.{w}.{ep.fold}.{pos}"))
                        average_gradients(params,world,active)
                        norm=torch.nn.utils.clip_grad_norm_(params,3.,error_if_nonfinite=True)
                        opt.step()
                        for ep,actual,event in pending:
                            ledger.record(ep,actual,event);seen[actual]+=1
                        metrics.append([local_loss,rows_done,float(norm),lr])
                    if fid and not np.all(seen==1):raise ValueError("Training scene was not fully supervised exactly once")
                    if rank==0:
                        write(out/f"group_logs/{global_group:05d}.json",{"epoch":epoch+1,"group":g,"installations":batch,
                             "total_gradient_steps":(global_group+1)*windows,"rank0_metrics_loss_query_count_grad_lr":metrics,"elapsed_since_start":round(time.monotonic()-t0,2)})
                    last=g+1==n_groups
                    if (g+1)%a["save_every"]==0 or last:
                        if world>1:dist.barrier()
                        if rank==0:
                            report={"epoch":epoch+1,"groups_in_epoch":g+1,"total_groups_in_epoch":n_groups,
                                    "gradient_steps":(global_group+1)*windows,"weight_update_utc":datetime.now(timezone.utc).isoformat()}
                            if last:
                                weight_path=out/f"epoch_{epoch+1}.pt"
                                torchsave(weight_path,{"state_dict":model.state_dict(),"model_kwargs":kwargs})
                                write(out/f"epoch_{epoch+1}.json",{**report,"weights_sha256":digest(weight_path)})
                            torchsave(resume,{"model":model.state_dict(),"optimizer":opt.state_dict(),"next_group":global_group+1})
                            write(out/"progress.json",report)
                            print(a["run"],epoch+1,g+1,n_groups,report["gradient_steps"],flush=True)
                        if world>1:dist.barrier()
            if world>1:dist.barrier()
        if rank==0:
            weights={f"epoch_{e}.pt":digest(out/f"epoch_{e}.pt") for e in range(1,a["epochs"]+1)}
            write(out/"finished.json",{"epochs":a["epochs"],"training_installations":len(names),"optimizer_steps":allsteps,"weights":weights,
                  "pilot":bool(a["pilot_scenes"]),"snapshot_config":digest(out/"config.json"),"epoch_coverage_requires_independent_audit":True})
    finally:
        if world>1 and dist.is_initialized():dist.destroy_process_group()


def main():
    import json
    pars=argparse.ArgumentParser(description=__doc__)
    pars.add_argument("--run",required=True);pars.add_argument("--source",required=True)
    pars.add_argument("--parent",default=str(MILESTONE/"deployment/best.pt"))
    pars.add_argument("--parent-run",default=str(ROOT/"runs/strict_growth_1200_v012_s41"))
    pars.add_argument("--model-options",type=json.loads,default={})
    pars.add_argument("--workers",type=int,default=12);pars.add_argument("--epochs",type=int,default=2)
    pars.add_argument("--windows",type=int,default=4);pars.add_argument("--chunk",type=int,default=512)
    pars.add_argument("--lr",type=float,default=.00012);pars.add_argument("--seed",type=int,default=41)
    pars.add_argument("--save-every",type=int,default=8);pars.add_argument("--pilot-scenes",type=int,default=0)
    args=pars.parse_args()
    if Path(sys.executable).parent.parent.name!="genshin":raise EnvironmentError("Use genshin")
    if not all(x>0 for x in (args.workers,args.epochs,args.windows,args.chunk,args.save_every)):raise ValueError("Invalid schedule")
    if Path(args.run).name!=args.run:raise ValueError("Run must be a single path component")
    out=ROOT/"experiments/source_refinement_v3/comparison/fullset"/args.run;out.mkdir(parents=True,exist_ok=True)
    with (out/"operator.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/"finished.json").exists():
            print("Completed",args.run);return
        prepare(args,out)
        endpoint=(ROOT/"tmp"/("full-coverage-gloo-"+uuid.uuid4().hex)).resolve().as_uri()
        os.environ["GLOO_SOCKET_IFNAME"]="lo"
        mp.start_processes(worker,args=(args.workers,str(out),endpoint),nprocs=args.workers,join=True,start_method="fork")

if __name__=="__main__":main()

