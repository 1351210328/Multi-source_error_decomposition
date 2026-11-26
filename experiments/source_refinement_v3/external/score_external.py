"""Score a previously locked external checkpoint on the same public support and unseen query commands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from collections import defaultdict
import fcntl
import importlib.util
import os
import sys
import json
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from kr300 import HERE,ROOT,SRC,RELEASE,sha,block,data,task,calc
from protocol import SEEDS,BUDGETS,MODES,choose_support,query_ids,pair_ids
from benchmark_methods import instantiate,load_weights
STAGE=HERE.parent
BASE_METHODS=("zero","physical","gp","physical_gp","robust_geometry","knn","extra_trees","set_total","set_parts","v012_standard","reference_839","parent","candidate")
EXTRA_FULL=("set_total_full","set_parts_full")
METHODS=(*BASE_METHODS,*EXTRA_FULL)

@lru_cache
def comparison_registry():
    release=read(STAGE/"selection/external_unlock.json")
    registry=release.get("comparison_registry_path",release.get("comparison_registry"))
    identity=release.get("comparison_registry_sha256")
    if not (registry and identity):
        raise ValueError("External unlock must pin internal comparison registry")
    path=resolve(registry)
    if sha(path)!=identity:raise ValueError("Internal comparison registry changed")
    return read(path)["methods"]

def net_identity(key):
    rec=comparison_registry()[key]
    code=resolve(rec["code_dir"]);weights=resolve(rec["checkpoint"])
    if rec["checkpoint_sha256"]!=sha(weights):raise ValueError("Full baseline checkpoint changed")
    hashes={q.name:sha(q) for q in sorted(code.glob("*.py"))}
    if hashes!=rec["source_files"]:raise ValueError("Full baseline source changed")
    return dict(code_dir=str(code),checkpoint=str(weights),weights_sha256=sha(weights),code_files=hashes)
HIST=ROOT/"milestones/01_v012_839_s41/deployment"
def read(p):return json.loads(p.read_bytes())
def atomic(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_name(p.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n");tmp.replace(p)
def resolve(x):
    p=Path(x);p=p if p.is_absolute() else ROOT/p
    p=p.resolve()
    if ROOT not in p.parents:raise ValueError("Expected project artifact")
    return p
def check_lock():
    select=STAGE/"selection/locked.json";unlock=STAGE/"selection/external_unlock.json"
    if not select.exists() or not unlock.exists():raise RuntimeError("First freeze internal candidate and complete internal blind evaluation")
    s=read(select);u=read(unlock)
    if u.get("allow_external")!=True:raise ValueError("No external authorization")
    if u.get("selection_sha256",u.get("locked_sha256",sha(select)))!=sha(select):raise ValueError("External release references another internal choice")
    c=resolve(s["checkpoint"]);code=resolve(s["code_dir"])
    if s.get("checkpoint_sha256")!=sha(c):raise ValueError("External model changed after selection")
    return dict(candidate=s["candidate"],weights_sha256=sha(c),code={f.name:sha(f) for f in sorted(code.glob("*.py"))},
                checkpoint=str(c),code_dir=str(code),selection_sha256=sha(select),external_unlock_sha256=sha(unlock))
def portable():
    spec=importlib.util.spec_from_file_location("ext_portable",RELEASE/"predict.py")
    saved=list(sys.path);sys.path.insert(0,str(RELEASE));mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod);sys.path[:]=saved;return mod
def validate_inputs(db,sup,ids,mode):
    public=task(db,sup,ids,mode in ("local_unlabelled","local_masked"))
    # Keep exactly the conditions declared for this task, constant across query chunks.
    group=set(x["load_group"] for x in public["support"]+public["query"])
    public["load_groups"]={k:v for k,v in public["load_groups"].items() if k in group}
    if mode=="local_unlabelled":
        public["load_groups"]={"unknown_all":{"mass_kg":block(),"com_flange_mm":block()}}
        for r in public["support"]+public["query"]:r["load_group"]="unknown_all"
    for r in public["query"]:
        if any(x in r for x in ("total_position_error_mm","measured_position_mm","actual_orientation_wxyz","contributions")):raise ValueError("Private query target")
    return public
def get_net(name,decision):
    if name in EXTRA_FULL:
        spec=net_identity(name);return load_weights(Path(spec["code_dir"]),Path(spec["checkpoint"]))
    if name=="candidate":return load_weights(Path(decision["code_dir"]),Path(decision["checkpoint"]))
    if name=="reference_839":return load_weights(HIST/"code",HIST/"best.pt")
    if name=="v012_standard":
        r=SRC/"runs/coverage_v012_std17";return load_weights(r/"code",r/"epoch_2.pt")
    return instantiate(name)
def predictions(network,pub,chunk=320):
    qs=pub["query"];zs=[];ps=[]
    cache=network.condition(dict(pub,query=[])) if hasattr(network,"condition") else None
    with torch.inference_mode():
        for start in range(0,len(qs),chunk):
            task_inputs=dict(pub,query=qs[start:start+chunk])
            result=network(task_inputs,support_cache=cache) if cache is not None else network(task_inputs)
            pred=result["total"].detach().double().cpu().numpy()
            if pred.shape!=(len(task_inputs["query"]),6) or not np.isfinite(pred).all():raise ValueError("Invalid predicted total")
            zs.append(pred)
            if result.get("parts") is not None:
                pa=result["parts"].detach().double().cpu().numpy();assert pa.shape==(len(pred),4,6) and np.isfinite(pa).all()
                if not np.allclose(pa.sum(1),pred,rtol=1e-5,atol=5e-5):raise ValueError("Source closure failed")
                ps.append(pa)
    return np.concatenate(zs),np.concatenate(ps) if ps else None
def cell(key,methods,decision,technical=False):
    db=data();it=read(HERE/"tasks.json")[key]
    w,mode,n,seed=[it[k] for k in ("workspace","mode","budget","seed")]
    sup=np.asarray(it["support_ids"]);ids=query_ids(db,w,mode)
    if technical:
        ids=np.flatnonzero((db["ws"]==w)&(db["roles"]=="technical"))
    assert len(sup)==n and not set(db["group"][ids])&set(db["group"][sup])
    pub=validate_inputs(db,sup,ids,mode)
    mod=portable();pub=mod.prepare(pub)
    folder=HERE/("technical_cells" if technical else "scores")/key
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"finished.json").exists():
        old=read(folder/"finished.json")
        if old["candidate_sha256"]!=decision["weights_sha256"] or set(old["method_files"])!=set(methods):raise ValueError("Cell identity mismatch")
        for method,h in old["method_files"].items():assert sha(folder/(method+".npz"))==h
        return key
    files={};max_parent_delta=None;parts_shift=None;exact=None;ref=None;candidate=None
    for name in methods:
        net=get_net(name,decision)
        pred,pa=predictions(net,pub)
        values={"ids":ids,"support":sup,"pred":pred}
        if pa is not None:values["parts"]=pa
        if name=="parent":ref=values
        if name=="candidate":candidate=values
        target=folder/(name+".npz");np.savez_compressed(target,**values);files[name]=sha(target)
    if ref is not None and candidate is not None:
        exact=bool(np.array_equal(ref["pred"],candidate["pred"]));max_parent_delta=float(np.max(np.abs(ref["pred"]-candidate["pred"])))
        parts_shift=np.sqrt(np.square(ref["parts"][:,:,:3]-candidate["parts"][:,:,:3]).sum(2).mean(0)).tolist()
    atomic(folder/"finished.json",{"key":key,"mode":mode,"workspace":w,"budget":n,"seed":seed,"rows":len(ids),
        "method_files":files,"candidate_sha256":decision["weights_sha256"],"parent_total_bitwise_equal":exact,
        "parent_candidate_total_max_absolute":max_parent_delta,"candidate_source_drift_mm_no_real_source_labels":parts_shift})
    return key
def resume(item):return cell(*item)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["technical","formal"])
    parser.add_argument("--workers",type=int,default=6);args=parser.parse_args()
    torch.set_num_threads(1)
    files=[HERE/n for n in ("acquire.py","kr300.py","protocol.py","tasks.json","field_audit.json","benchmark_methods.py","score_external.py","summarize.py","gtpn_external.py","gtpn_arch.py","data_origin.json","EXTERNAL_PROTOCOL.md")]
    for f in files:
        if not f.is_file():raise FileNotFoundError(f)
    official=read(HERE/"data_origin.json")
    for n,v in official["data_files"].items():assert sha(HERE/"raw"/n)==v["sha256"]
    if args.mode=="formal":
        decision=check_lock()
        if read(HERE/"admission.json")["protocol_sha256"]!=sha(HERE/"frozen_protocol.json"):raise ValueError("Missing frozen external admission")
    else:decision={"candidate":"technical-test-using-existing-frozen-parent","checkpoint":str(RELEASE/"best.pt"),"code_dir":str(RELEASE/"code"),"weights_sha256":sha(RELEASE/"best.pt")}
    dest=HERE/("registration.json" if args.mode=="formal" else "technical_registration.json")
    methods=METHODS if args.mode=="formal" else BASE_METHODS
    full={key:net_identity(key) for key in EXTRA_FULL} if args.mode=="formal" else {}
    reg={"matched_full_data":full,"protocol_files_sha256":{f.name:sha(f) for f in files},"methods":methods,"context":decision,
         "v012_standard":sha(SRC/"runs/coverage_v012_std17/epoch_2.pt"),"839":sha(HIST/"best.pt"),"parent":sha(RELEASE/"best.pt"),
         "classical":sha(ROOT/"experiments/v001/baselines.py")}
    if dest.exists():
        if read(dest)!=json.loads(json.dumps(reg)):raise ValueError("Pinned evaluation inputs changed")
    else:atomic(dest,reg)
    keys=list(read(HERE/"tasks.json"))
    if args.mode=="technical":
        keys=["w1_local_known_n8_s17","w2_local_masked_n16_s29","w2_workspace_transfer_n8_s17","w1_local_unlabelled_n8_s17","w2_middle_mass_transfer_n8_s17"]
    with (HERE/(args.mode+".lock")).open("a") as fh:
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=[(k,methods,decision,args.mode=="technical") for k in keys]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,k in enumerate(pool.map(resume,jobs)):print(i+1,len(keys),k,flush=True)
    if args.mode=="formal":
        from summarize import summarize
        summarize()
if __name__=="__main__":main()

