"""Fit bounded source reallocations on a fixed sequence of matched public episode pairs."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import time
import torch
from tools_model import HERE,ROOT,load_parent,source_forward,save_checkpoint,atomic,digest
from paired_objective import loss_pair


def parse_files(folder,prefix):
    files=sorted(folder.glob(prefix+"*.pt"))
    if not files:raise RuntimeError("Missing registered features for "+prefix)
    return files

def load_pairs(files):
    values=[]
    for p in files:
        x=torch.load(p,weights_only=True,map_location="cpu")
        values.extend(x["episodes"])
    if len({e["id"] for e in values})!=len(values):raise ValueError("Repeated pair identity")
    return values

def vec_rmse(v):return float(v.square().sum(-1).mean().sqrt())

def cell_metrics(a,b,entry):
    ay,by=entry["a"][4],entry["b"][4]
    re=(b-a)-(by-ay)
    def rms_each(x):
        return torch.stack([x[:,:,:3].square().sum(-1).mean(0).sqrt(),
                            x[:,:,3:].square().sum(-1).mean(0).sqrt()],1).tolist()
    return {"response":rms_each(re),"absolute":rms_each(torch.cat((a-ay,b-by))),
            "truth_response":rms_each(by-ay),"predicted_response":rms_each(b-a)}

def evaluate(net,entries,baseline=False):
    import numpy as np
    table=[]
    with torch.no_grad():
        for e in entries:
            a=e["a"][0] if baseline else source_forward(net,e["a"])
            b=e["b"][0] if baseline else source_forward(net,e["b"])
            row={k:e[k] for k in ("id","parent","model","mechanism","profile","frame","budget","seed")}
            row.update(cell_metrics(a,b,e));table.append(row)
    # Same weight per perturbation within parent, parent within model and model across catalogue.
    def agg(rs):
        groups=defaultdict(list)
        for r in rs:groups[(r["model"],r["parent"],r["mechanism"])].append(r)
        result={}
        for f in ("response","absolute","truth_response","predicted_response"):
            g=defaultdict(list)
            for (m,p,t),rows in groups.items():g[(m,p)].append(np.mean([r[f] for r in rows],axis=0))
            by_model=defaultdict(list)
            for (m,p),v in g.items():by_model[m].append(np.mean(v,axis=0))
            result[f]=np.mean([np.mean(v,axis=0) for v in by_model.values()],axis=0).tolist()
        return result
    result={"all":agg(table),"by_mechanism":{},"by_profile":{}}
    for key in ("mechanism","profile"):
        for v in sorted({r[key] for r in table}):result["by_"+key][v]=agg([r for r in table if r[key]==v])
    return {"summary":result,"cells":table}

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",required=True,type=Path)
    p.add_argument("--name",required=True);p.add_argument("--delta",type=float,required=True)
    p.add_argument("--payload-only",action="store_true");p.add_argument("--no-contrast",action="store_true");p.add_argument("--lr",type=float,default=.0015)
    p.add_argument("--order-seed",type=int,default=49031)
    p.add_argument("--pilot",action="store_true");p.add_argument("--batches",type=int,default=8)
    p.add_argument("--epochs",type=int,default=2);a=p.parse_args()
    net,kwargs=load_parent()
    net.allocation.use_contrast=not a.no_contrast
    kwargs=dict(kwargs,allocation_contrast=not a.no_contrast)
    if a.payload_only:
        # The first 20 output coordinates are the 5x2 coefficients for installation and joint.
        # Their zero initialization and zero gradients enforce exact fixed source outputs.
        for par in net.allocation.weights[-1].parameters():
            fixed=torch.ones_like(par);fixed[:20]=0
            par.register_hook(lambda gradient,mask=fixed:gradient*mask)
    opt=torch.optim.AdamW(net.allocation.parameters(),lr=a.lr,weight_decay=1e-4)
    out=HERE/"runs"/a.name;out.mkdir(parents=True,exist_ok=True)
    if (out/"done.json").exists():raise ValueError("Completed candidate")
    training=[]
    for ep in range(a.epochs):
        training.append(load_pairs(parse_files(a.cache,"train_"+str((103,211)[ep])+"_")))
    dev=load_pairs(parse_files(a.cache,"development_307_" if a.pilot else "development_397_"))
    if not a.pilot:
        pair_dir=HERE.parent/"pairs/audit"
        for role,panels in (("train",training),("development",[dev])):
            accepted=set(json.loads((pair_dir/("closed_"+role+".json")).read_bytes())["accepted_ids"])
            for rows in panels:
                counts=defaultdict(int)
                for item in rows:counts[item["variant"]]+=1
                if set(counts)!=accepted or set(counts.values())!={12}:
                    raise ValueError("Incomplete physically accepted "+role+" panel")
    trainids={x["parent"] for rows in training for x in rows};devids={x["parent"] for x in dev}
    if trainids&devids:raise ValueError("Physical parent overlaps train/development")
    opts=dict(name=a.name,parent=digest(HERE.parents[1]/"full_coverage_v2/runs/coverage_rebase_std17/epoch_2.pt"),
              protocol=[sorted(x["id"] for x in rows) for rows in training],development=sorted(x["id"] for x in dev),
              train_parents=sorted(trainids),dev_parents=sorted(devids),delta=a.delta,lr=a.lr,batch=a.batches,
              order_seed=a.order_seed,contrast=not a.no_contrast,payload_only=a.payload_only,epochs=a.epochs,pilot=a.pilot,
              code={f.name:digest(f) for f in [Path(__file__),HERE/"runtime/allocation.py",HERE/"runtime/model.py",HERE/"paired_objective.py",HERE/"tools_model.py"]})
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_bytes())!=opts:raise ValueError("Candidate protocol changed")
    atomic(out/"protocol.json",opts);atomic(out/"parent_development.json",evaluate(net,dev,baseline=True))
    summaries=[];steps=0
    for ep,entries in enumerate(training):
        ordered=sorted(entries,key=lambda e:sha256(f"{a.order_seed}/{ep}/{e['id']}".encode()).hexdigest())
        updates=[];net.allocation.train()
        for off in range(0,len(ordered),a.batches):
            window=ordered[off:off+a.batches];opt.zero_grad(set_to_none=True);stats=[]
            for e in window:
                A=e["a"];B=e["b"];ah=source_forward(net,A);bh=source_forward(net,B)
                loss,point,pair=loss_pair(ah,bh,A[4],B[4],A[5],a.delta)
                (loss/len(window)).backward();stats.append([float(x.detach()) for x in (loss,point,pair)])
            norm=float(torch.nn.utils.clip_grad_norm_(net.allocation.parameters(),2.,error_if_nonfinite=True));opt.step()
            updates.append({"ids":[e["id"] for e in window],"grad_norm":norm,"objectives":stats});steps+=1
        net.allocation.eval();tag=f"epoch_{ep+1}"
        ck=out/(tag+".pt");save_checkpoint(net,kwargs,ck)
        ev=evaluate(net,dev);atomic(out/(tag+"_dev.json"),ev)
        atomic(out/(tag+"_updates.json"),updates);summaries.append(ev["summary"])
        print(a.name,tag,ev["summary"]["all"],flush=True)
    atomic(out/"done.json",{"training_epochs":a.epochs,"optimizer_steps":steps,"paired_training_presentations":sum(map(len,training)),
        "dev_conditions":len(dev),"train_count_each_epoch":list(map(len,training)),"dev_summaries":summaries,
        "weight_sha256":{f"epoch_{k+1}.pt":digest(out/f"epoch_{k+1}.pt") for k in range(a.epochs)}})
if __name__=="__main__":main()
