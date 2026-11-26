"""Fit-ready sufficient statistics for conserved regression. Rows never cross installation roles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from inference.predict import load_model_class
from experiments.world_sources_v4.budgets.world_budget import open_world,scene_ids,episodes,BUDGETS
RELEASE=ROOT/"experiments/source_refinement_v3/models/inv_v2_delta4_no_gate_e2/best.pt"
REGISTRY=ROOT/"experiments/source_refinement_v3/pairs/design.json"
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def dh(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(p,d):
    tmp=p.with_name(p.name+f".{os.getpid()}.tmp");tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
def init():
    global NET,COMP
    torch.set_num_threads(1)
    cls=load_model_class(HERE/"code");ck=torch.load(RELEASE,weights_only=True,map_location="cpu")
    NET=cls(**ck["model_kwargs"])
    result=NET.load_state_dict(ck["state_dict"],strict=False)
    if result.missing_keys!=["source_coefficients"] or result.unexpected_keys:raise ValueError(result)
    NET.eval()
    COMP=cls.forward.__globals__["reference_components"]
def protocol():
    code={str(p.name):dh(p) for p in sorted((HERE/"code").glob("*.py"))}
    return {"version":1,"checkpoint_sha256":dh(RELEASE),"code_files":code,"worker_sha256":dh(Path(__file__)),
        "populations":["exact previously registered 86 training parents","all 3013 train","all 433 development"],"world_only":True,
        "profiles":["full","mixed","position_only","scene_hidden","load_hidden","orientation_hidden"],"budgets":list(BUDGETS),
        "source_labels":"absolute 4-vector simulated means, world XYZ mm and rotation vector degrees",
        "budget_assignment":"balanced within robot model by fixed hash permutation, one context per installation; complementary disjoint query folds cover all physical rows", 
        "candidate_families":["equal source risk","inverse train-only RMS source risk"],"ridge":0.01,
        "decision":"Choose among trained candidates meeting all eight development RMS thresholds of released v3 (weak inequalities). Rank by minimum worst selected/released among eight metrics, tie by mean ratio then name. If none dominates, report and keep incumbent. No test decisions."}
def schedule(role):
    ids=list(scene_ids(role))
    manifest=ROOT/"production/strict_v1/freeze_audit_v1/standard4300.jsonl"
    models={v["physical_id"]:v["robot_model"] for v in map(json.loads,manifest.read_text().splitlines())}
    prof=protocol_fast_profiles()
    grid=[(b,m,l) for m in prof for b in BUDGETS for l in ("spread","paired")]
    rows=[]
    for model in sorted({models[f] for f in ids}):
        sub=sorted((f for f in ids if models[f]==model),key=lambda f:sha("order9181/"+f))
        pattern=sorted(grid,key=lambda v:sha(str(v)+model+"world1608"))
        for i,f in enumerate(sub):rows.append((role,f,*pattern[i%len(pattern)]))
    return rows
def protocol_fast_profiles():return ("full","mixed","position_only","scene_hidden","load_hidden","orientation_hidden")
def record(spec):
    role,f,budget,profile,layout=spec
    dst=HERE/"stats"/role/(f+".npz")
    if dst.is_file():return
    scene=open_world(f,expected_split=role)
    gram=np.zeros((2,4,24,24));rhs=np.zeros((2,4,24));ref_sse=np.zeros((2,4));old_sse=np.zeros((2,4))
    total_sse=np.zeros(2);seen=np.zeros(scene.n_rows,np.uint8);closures=np.zeros(3)
    seed=21573 if role=="development" else 19361
    with torch.inference_mode():
        for ep in episodes(scene,budget,seed,profile=profile,layout=layout):
            cache=NET.condition(ep.context()["inputs"])
            for start in range(0,len(ep.query_rows),512):
                ix=ep.query_rows[start:start+512];task=ep.task(ix)
                pub=task["inputs"];o,old,basis=COMP(NET,pub,cache)
                base=o["parts"].double().numpy();new=old.double().numpy();y=ep.numeric(ix)[1]
                target=np.concatenate((y["source_position_mean_mm"],y["source_orientation_rotvec_deg"]),axis=-1)
                total=np.concatenate((y["total_position_mean_mm"],y["total_orientation_rotvec_deg"]),axis=-1)
                got=o["total"].double().numpy()
                if np.max(np.abs(target.sum(1)-total))>1e-7:raise ValueError("Truth not additive")
                for j,z in enumerate((base,new)):closures[j]=max(closures[j],np.abs(z.sum(1)-got).max())
                if max(closures)>5e-5:raise ValueError("Predictions or truth are not closed")
                err=target-base;old_err=target-new
                for axis in range(2):
                    sl=slice(axis*3,axis*3+3)
                    v=basis[:,:,sl,:].double().numpy()
                    x=np.ascontiguousarray(v.transpose(0,2,1,3).reshape(-1,24))
                    for src in range(4):
                        if src<3:
                            slp=slice(src*8,(src+1)*8);a=x[:,slp];g=a.T@a
                            gram[axis,src,slp,slp]+=g;rhs[axis,src,slp]+=a.T@err[:,src,sl].reshape(-1)
                        else:
                            gram[axis,src]+=x.T@x;rhs[axis,src]-=x.T@err[:,src,sl].reshape(-1)
                    ref_sse[axis]+=np.square(err[:,:,sl]).sum((0,2));old_sse[axis]+=np.square(old_err[:,:,sl]).sum((0,2))
                    total_sse[axis]+=np.square(total[:,sl]-got[:,sl]).sum()
                seen[ix]+=1
    if not np.all(seen==1):raise ValueError("Exhaustive scene coverage failed")
    if not np.all(np.isfinite([gram.sum(),rhs.sum(),ref_sse.sum(),old_sse.sum(),total_sse.sum()])):raise ValueError("Nonfinite")
    tmp=dst.with_suffix(".tmp."+str(os.getpid())+".npz")
    np.savez_compressed(tmp,role=role,model=scene.model,scene=f,raw_sha256=scene.raw_sha256,rows=len(seen),
        budget=budget,profile=profile,layout=layout,gram=gram,rhs=rhs,parent=ref_sse,legacy=old_sse,total=total_sse,closure=closures)
    tmp.replace(dst)
def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=16);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    doc=protocol();pf=HERE/"protocol.json"
    if pf.exists() and json.loads(pf.read_bytes())!=doc:raise RuntimeError("Frozen protocol changed")
    if not pf.exists():write(pf,doc)
    all_rows=[]
    for role in ("train","development"):
        (HERE/"stats"/role).mkdir(exist_ok=True,parents=True)
        all_rows.extend(schedule(role))
    if a.smoke:
        init();record(all_rows[0]);print(all_rows[0]);return
    targeted={r["parent"] for r in json.loads(REGISTRY.read_bytes())["roles"] if r["role"]=="train"}
    order=sorted(all_rows,key=lambda t:(0 if t[1] in targeted or t[0]=="development" else 1,sha(t[1])))
    assert sum(t[1] in targeted for t in order)==86
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,mp_context=mp.get_context("fork")) as pool:
        for k,_ in enumerate(pool.map(record,order),1):
            if k%100==0:print(k,len(order),flush=True)
    write(HERE/"coverage_complete.json",dict(training=3013,development=433,settings=len(order),protocol=dh(pf)))
if __name__=="__main__":main()
