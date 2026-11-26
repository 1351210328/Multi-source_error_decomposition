"""Paired point/difference factorial baselines under real gradient updates and a common support/query schedule."""
import argparse
from datetime import timedelta
import fcntl
import math
import os
from pathlib import Path
import shutil
import time
import uuid
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from common import digest,read,write,truth
from methods import ROOT,STAGE,OLD,ARCHIVE,load_weights
from schedule import cases,read_pair,task_key,TRAIN_SEEDS
import sys
sys.path.insert(0,str(ROOT/"experiments/v001"))
from losses import objective

def scaled_loss(point,truth,radius):
    scale=point.new_tensor([1.]*3+[math.pi*radius/180.]*3)
    return torch.nn.functional.smooth_l1_loss((point-truth)*scale,torch.zeros_like(point))
def covariance_loss(pair, left,right):
    sa=truth(pair["a"])[1];sb=truth(pair["b"])[1]
    pr=right["parts"]-left["parts"]
    return scaled_loss(pr,pr.new_tensor(sb-sa),pair["a"]["inputs"]["scene"]["robot_nominal"]["reach_reference_mm"])
def average(parameters,n):
    flat=torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).flatten() for p in parameters])
    mask=torch.tensor([int(p.grad is not None) for p in parameters],dtype=torch.int32)
    dist.all_reduce(flat);dist.all_reduce(mask)
    flat.div_(n);pos=0
    for p,m in zip(parameters,mask):
        p.grad=flat[pos:pos+p.numel()].view_as(p) if m else None;pos+=p.numel()
def save(path,o):
    tmp=path.with_suffix(".partial."+str(os.getpid()));torch.save(o,tmp);os.replace(tmp,path)
def worker(rank,world,path,uri):
    out=Path(path);cfg=read(out/"config.json");torch.set_num_threads(1);torch.manual_seed(8352)
    dist.init_process_group("gloo",init_method=uri,rank=rank,world_size=world,timeout=timedelta(minutes=20))
    try:
        net=load_weights(out/"code",out/"parent.pt");net.train()
        if hasattr(net,"direct"):net.direct.requires_grad_(False)
        pars=[p for p in net.parameters() if p.requires_grad];opt=torch.optim.AdamW(pars,lr=cfg["lr"],weight_decay=1e-5)
        kwargs=torch.load(out/"parent.pt",weights_only=True)["model_kwargs"]
        catalog=read(out/"training_variants.json")
        grids=[cases(catalog,seed) for seed in TRAIN_SEEDS];steps=math.ceil(len(grids[0])/world)
        resume=out/"state.pt";step0=0
        if resume.exists():
            ck=torch.load(resume,weights_only=True,map_location="cpu");net.load_state_dict(ck["state"]);opt.load_state_dict(ck["optim"]);step0=ck["next"]
        first=time.monotonic()
        for e,grid in enumerate(grids):
            for g in range(steps):
                step=e*steps+g
                if step<step0:continue
                batch=grid[g*world:(g+1)*world];n=len(batch)
                opt.zero_grad(set_to_none=True);row=None
                if rank<n:
                    spec=batch[rank];t=read_pair(spec)
                    x,y=t["a"],t["b"];pr1=net(x["inputs"]);pr2=net(y["inputs"])
                    point=.25*(objective(x,pr1,2.,.1)+objective(y,pr2,2.,.1))
                    contrast=covariance_loss(t,pr1,pr2)
                    loss=point+cfg["delta"]*contrast
                    if not torch.isfinite(loss):raise FloatingPointError("Non-finite paired training loss")
                    loss.backward()
                    row={"task_key":task_key(spec),"episode_id":str(t["episode_id"]),"point":float(point.detach()),"delta":float(contrast.detach())}
                average(pars,n)
                grad=float(torch.nn.utils.clip_grad_norm_(pars,3.,error_if_nonfinite=True))
                lr=cfg["lr"]*(.25+.75*(1+math.cos(math.pi*step/max(1,steps*2-1)))/2)
                for gr in opt.param_groups:gr["lr"]=lr
                opt.step()
                rows=[None]*world if rank==0 else None
                dist.gather_object(row,rows,dst=0)
                if rank==0:
                    rec={"step":step+1,"epoch":e+1,"grad_norm":grad,"lr":lr,"committed":[z for z in rows if z is not None]}
                    write(out/"updates"/f"{step:05d}.json",rec)
                    if (g+1)%16==0 or g+1==steps:
                        save(resume,{"state":net.state_dict(),"optim":opt.state_dict(),"next":step+1})
                        if g+1==steps:
                            f=out/f"epoch_{e+1}.pt";save(f,{"model_kwargs":kwargs,"state_dict":net.state_dict()})
                            write(out/f"epoch_{e+1}.json",{"sha256":digest(f),"episodes":len(grid),"steps":step+1})
                        print(cfg["name"],e+1,g+1,steps,round(time.monotonic()-first,1),flush=True)
        if rank==0:
            receipts=[read(p) for p in sorted((out/"updates").glob("*.json"))]
            recorded=[q["task_key"] for r in receipts for q in r["committed"]]
            expected=[task_key(t) for grid in grids for t in grid]
            if recorded!=expected or len(set(recorded))!=len(recorded):raise ValueError("Gradient receipts disagree with the full paired plan")
            write(out/"finished.json",{"episodes":len(expected),"independent_parents":len({x["parent"] for x in catalog}),
                 "paired_variants":len(catalog),"merged_task_keys_sha256":__import__("hashlib").sha256("".join(recorded).encode()).hexdigest(),
                 "weights_sha256":digest(out/"epoch_2.pt")})
    finally:dist.destroy_process_group()
def main():
    p=argparse.ArgumentParser();p.add_argument("--name",required=True,choices=("original_point","original_delta","set_point","set_delta"))
    p.add_argument("--lr",type=float);p.add_argument("--delta-coeff",type=float,default=4.)
    a=p.parse_args();name=a.name;out=STAGE/"comparison/runs"/name;out.mkdir(parents=True,exist_ok=True)
    with (out/"operator.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from pairs.dataset import list_pairs
        planned=list_pairs("train",ready_only=False,mode="native");ready=list_pairs("train",ready_only=True,mode="native")
        tally=read(STAGE/"pairs/population_train.json")
        accepted=set(tally["accepted_ids"]);available={v["variant"] for v in ready}
        if not accepted or accepted!=available or not accepted<={v["variant"] for v in planned}:
            raise ValueError("Actual data must match the independent physical closure receipt")
        ck=OLD/"epoch_2.pt" if name.startswith("original") else STAGE/"comparison/fullset/set_parts/epoch_2.pt"
        code=ck.parent/"code"
        lr=a.lr or (.00012 if name.startswith("original") else .00025)
        catalog=sorted([{k:v[k] for k in ("parent","variant","model","brand","mechanism")} for v in ready],key=lambda x:x["variant"])
        cfg={"name":name,"lr":lr,"delta":0. if name.endswith("point") else a.delta_coeff,"optimizer":"AdamW","batch_pairs":8,
             "training_plan_sha256":digest(STAGE/"pairs/design.json"),"parent_weights_sha256":digest(ck),
             "epochs":2,"native_population_sha256":digest(STAGE/"pairs/population_train.json"),"n_query_per_side":24,"training_code":digest(Path(__file__)),"scheduler":digest(Path(__file__).with_name("schedule.py"))}
        if (out/"config.json").exists():
            if read(out/"config.json")!=cfg or read(out/"training_variants.json")!=catalog:raise ValueError("Registered training inputs changed")
        else:
            shutil.copytree(code,out/"code",ignore=shutil.ignore_patterns("__pycache__"));shutil.copy2(ck,out/"parent.pt")
            write(out/"training_variants.json",catalog);write(out/"config.json",cfg)
        if (out/"finished.json").exists():print("already verified",name);return
        os.environ["GLOO_SOCKET_IFNAME"]="lo";uri=(ROOT/"tmp"/("source-refine-"+uuid.uuid4().hex)).resolve().as_uri()
        mp.start_processes(worker,args=(8,str(out),uri),nprocs=8,start_method="fork",join=True)
if __name__=="__main__":main()

