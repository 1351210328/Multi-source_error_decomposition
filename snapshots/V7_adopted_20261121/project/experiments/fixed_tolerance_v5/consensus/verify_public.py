"""Check selected public inference against development-cache arithmetic and frozen totals."""
from collections import Counter
import gc
import json
from pathlib import Path
import sys
import numpy as np
import torch
from evaluate import HERE,ROOT,SOURCE_DIR,BASE,weight_set,step,groups,NAMES
from fit_consensus import digest,write
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes
from inference.predict import load_model_class

def model(file,code):
    ck=torch.load(file,weights_only=True,map_location="cpu")
    n=load_model_class(code)(**ck["model_kwargs"]);n.load_state_dict(ck["state_dict"],strict=True)
    return n.eval()

def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    return a==b

def main():
    torch.set_num_threads(1)
    cfg=json.loads((HERE/"development_selection.json").read_bytes())
    scn=json.loads((HERE.parent/"threshold/protocol.json").read_bytes())["assignments"]
    selected=sys.argv[1] if len(sys.argv)>1 else cfg["chosen"];w=weight_set()[NAMES.index(selected)]
    checkpoint=HERE/"best.pt" if selected==cfg["chosen"] else Path(cfg["candidate_files"][selected]["checkpoint"])
    released=model(checkpoint,HERE/"code");old=model(BASE,BASE.parent/"code")
    groupset={}
    for v in scn:
        groupset.setdefault((v["profile"],v["layout"]),v)
    records=[];max_err=0.;maxclosure=0.;total_agree=True;completion_agree=True
    with torch.inference_mode():
        for i,((profile,layout),v) in enumerate(sorted(groupset.items())):
            sid=v["physical_id"];b=(8,16,32,64,128,256)[i%6]
            s=open_world(sid,"development")
            with np.load(SOURCE_DIR/"cache/development"/(sid+"_"+str(b)+".npz"),allow_pickle=False) as z:
                source=z["err"]+step(z["delta4"],z["bank"],groups(z["ctx"]),w)
                row_map=np.empty(len(z["row"]),dtype=np.int64);row_map[z["row"]]=np.arange(len(z["row"]))
            for ep in episodes(s,b,v["seed"],profile,layout):
                ids=ep.query_rows[:19]
                task=ep.task(ids);public=task["inputs"]
                prediction=released(public);reference=old(public)
                total_agree &= torch.equal(prediction["total"],reference["total"])
                oldextras=set(prediction)&set(reference)-{"parts","total"}
                for key in oldextras:
                    completion_agree &= same(prediction[key],reference[key])
                labels=ep.numeric(ids)[1]
                truth=np.concatenate([labels["source_position_mean_mm"],labels["source_orientation_rotvec_deg"]],axis=-1)
                exact=prediction["parts"].double().numpy()-truth
                max_err=max(max_err,float(np.abs(source[row_map[ids]]-exact).max()))
                maxclosure=max(maxclosure,float((prediction["parts"].sum(1)-prediction["total"]).abs().max()))
                records.append(dict(sid=sid,profile=profile,layout=layout,b=b,fold=ep.fold,rows=len(ids)))
    if not total_agree or not completion_agree or max_err>2e-5 or maxclosure>2e-5:raise ValueError((total_agree,completion_agree,max_err,maxclosure))
    write(HERE/("public_replay.json" if selected==cfg["chosen"] else "public_replay_"+selected+".json"),dict(selected=selected,checkpoint=digest(checkpoint),total_bitwise_identical=bool(total_agree),
       auxiliary_tensor_fields_bitwise_identical=bool(completion_agree),maximum_source_residual_disagreement_mm_or_deg=max_err,
       max_additive_closure_mm_or_deg=maxclosure,query_count=sum(r["rows"] for r in records),tasks=records))
    print("public replay",selected,len(records),sum(r["rows"] for r in records),max_err,maxclosure,flush=True)
if __name__=="__main__":main()

