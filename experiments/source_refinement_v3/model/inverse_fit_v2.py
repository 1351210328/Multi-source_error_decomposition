"""Calibrate a scalar for the public inverse solver on frozen physical training pairs."""
import argparse
import json
import math
from pathlib import Path
import sys
import torch
from tools_model import HERE,ROOT,digest,atomic,load_parent,source_forward,PARENT
from fit import load_pairs,parse_files,evaluate
from audit_candidates import compare
torch.set_num_threads(1)
PHYS=HERE/"inverse_cache_v2"
BASE=HERE/"formal_cache"
RUN=HERE/"runs"
SPECS={"inv_v2_parent":("parent",4.,True),"inv_v2_delta4":("c_delta4",4.,True),
       "inv_v2_point":("c_point",0.,True),"inv_v2_delta4_no_gate":("c_delta4",4.,False)}

def load_episodes(role,seed):
    raw=load_pairs(parse_files(BASE,f"{role}_{seed}_"))
    lookup={}
    for f in parse_files(PHYS,f"{role}_{seed}_"):lookup.update(torch.load(f,weights_only=True,map_location="cpu"))
    if set(e['id'] for e in raw)!=set(lookup):raise ValueError("Physical features did not cover same native pairs")
    accepted=set(json.loads((HERE.parent/f"pairs/audit/closed_{role}.json").read_bytes())["accepted_ids"])
    if {e['variant'] for e in raw}!=accepted or len(raw)!=12*len(accepted):raise ValueError("Wrong accepted native IDs")
    for e in raw:e['inverse']=lookup[e['id']]
    return raw

@torch.no_grad()
def align(net,entries,gate):
    tg=[];steps=[];prepared=[];counts=[0,0]
    for e in entries:
        base=[];vec=[]
        for side,feature in zip(("a","b"),e['inverse']):
            item=e[side];base.append(source_forward(net,item))
            step,q=feature;step=step*q[0] if gate else step
            vec.append(step);counts[0]+=int(bool(step.abs().max()>0));counts[1]+=1
        multiplier=base[0].new_tensor([1.]*3+[e['a'][5]*math.pi/180.]*3)
        tg.append(torch.stack([(base[k][:,2:]-e[side][4][:,2:])*multiplier for k,side in enumerate(("a","b"))]))
        steps.append(torch.stack([torch.stack((z,-z),1)*multiplier for z in vec]))
        prepared.append((e,base,vec))
    return (torch.cat(tg,1).double(),torch.cat(steps,1).double()),prepared,counts

def solver(data,lam):
    B,U=data;dB=B[1]-B[0];dU=U[1]-U[0]
    # The source-and-side normalizers cancel: fixed installation and joint have zero derivative.
    def derivative(z):return float((torch.clamp(B+z*U,-1,1)*U).mean()+lam*(torch.clamp(dB+z*dU,-1,1)*dU).mean())
    lo,hi=0.,2.
    if derivative(lo)>=0:return lo,[derivative(lo),derivative(hi)]
    if derivative(hi)<=0:return hi,[derivative(lo),derivative(hi)]
    for _ in range(33):
        mid=(lo+hi)/2
        if derivative(mid)>0:hi=mid
        else:lo=mid
    return (lo+hi)/2,[derivative(lo),derivative(hi)]

def predict_rows(prepared,g):
    for e,base,v in prepared:
        e2=e.copy()
        for idx,side in enumerate(("a","b")):
            z=g*v[idx];zero=torch.zeros_like(z)
            parts=base[idx]+torch.stack([zero,zero,z,-z],1)
            if float((parts.sum(1)-base[idx].sum(1)).abs().max())>2e-4:raise ValueError("Source sum drift")
            e2[side]=(parts,*e[side][1:])
        yield e2

def main():
    p=argparse.ArgumentParser();p.add_argument("name",choices=SPECS);a=p.parse_args()
    base,lam,gate=SPECS[a.name]
    out=RUN/a.name;out.mkdir(exist_ok=True)
    if (out/"done.json").is_file():return
    dev=load_episodes("development",397);tr=[load_episodes("train",k) for k in (103,211)]
    if {e['parent'] for e in tr[0]} & {e['parent'] for e in dev}:raise ValueError("Duplicate parent")
    nr,k=load_parent()
    parent_eval=evaluate(nr,dev,baseline=True);atomic(out/"parent_development.json",parent_eval)
    src=PARENT if base=="parent" else RUN/base/"epoch_2.pt"
    if base!="parent":
        ck=torch.load(src,weights_only=True,map_location="cpu");nr.load_state_dict(ck["state_dict"]);k=ck["model_kwargs"]
    opts={"base":base,"base_sha256":digest(src),"learned_risk":"joint symmetric point Huber plus lambda times paired Huber","lambda":lam,"gate":gate,
          "stage":"two-stage scalar convex ERM; frozen allocation held constant at base epoch2 during calibration",
          "protocol":[sorted(e["id"] for e in ep) for ep in tr],"development":sorted(e["id"] for e in dev),
          "physical_code":{str(f.name):digest(f) for f in [HERE/"inverse_runtime_v2/model.py",HERE/"inverse_runtime_v2/nonlinear_load.py",HERE/"inverse_cache_v2.py",Path(__file__)]}}
    atomic(out/"protocol.json",opts)
    _,devpre,devcount=align(nr,dev,gate)
    training=[];records=[]
    for i,epoch in enumerate(tr):
        data,_,count=align(nr,epoch,gate);training.append(data)
        combined=tuple(torch.cat([v[k] for v in training],1) for k in (0,1))
        gain,derivs=solver(combined,lam)
        state=nr.state_dict();state["inverse_gain"]=torch.tensor(gain,dtype=torch.float32)
        kw={**k,"inverse_strength":gain,"inverse_evidence":gate}
        tag=f"epoch_{i+1}"
        torch.save(dict(model_kwargs=kw,state_dict=state),out/(tag+".pt"))
        ev=evaluate(None,list(predict_rows(devpre,float(state["inverse_gain"]))),baseline=True)
        atomic(out/(tag+"_dev.json"),ev)
        cis={m:compare(parent_eval,ev,m) for m in ev['summary']['by_mechanism']}
        atomic(out/(tag+"_paired_ci.json"),dict(changes=cis))
        row=dict(epoch=i+1,paired_training_presentations=sum(len(z) for z in tr[:i+1]),train_episode_sides_activated=count,
                 development_episode_sides_activated=devcount,derivative_at_solution=derivs,gain=gain,
                 flex=ev["summary"]["by_mechanism"]["flex"]["response"],
                 absolutes=ev["summary"]["all"]["absolute"],checkpoint_sha256=digest(out/(tag+".pt")))
        records.append(row);print(a.name,row,flush=True)
    atomic(out/"done.json",dict(training_epochs=2,dev_conditions=len(dev),paired_training_presentations=sum(map(len,tr)),train_count_each_epoch=list(map(len,tr)),records=records,
        weight_sha256={f"epoch_{i+1}.pt":r["checkpoint_sha256"] for i,r in enumerate(records)}))
if __name__=="__main__":main()

