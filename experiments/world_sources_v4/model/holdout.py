"""One locked evaluation, same world queries for the six support sizes and three estimators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
import torch
import collect as c
import fit as f

OUT=c.HERE/"locked_test"
METHODS=("released_v3","refinement_off","selected")
SEED=701199
SOURCES=("install","joint","payload","unknown")
AXES=("X_mm","Y_mm","Z_mm","rot_X_deg","rot_Y_deg","rot_Z_deg")

def init():
    c.init()
    global THETA,ACTUAL
    selection=json.loads((c.HERE/"development_selection.json").read_bytes())
    if selection["selected"]=="released_v3":THETA=None
    else:
        ckpt=c.HERE/"best.pt"
        if c.dh(ckpt)!=selection["selected_model_sha256"]:raise ValueError("Selected model differs")
        ck=torch.load(ckpt,weights_only=True,map_location="cpu")
        THETA=ck["state_dict"]["source_coefficients"].repeat_interleave(3,0).permute(1,0,2)
        c.NET.load_state_dict(ck["state_dict"])
    bundle=torch.load(c.RELEASE,weights_only=True,map_location="cpu")
    ACTUAL=c.load_model_class(c.RELEASE.parent/"code")(**bundle["model_kwargs"]);ACTUAL.load_state_dict(bundle["state_dict"]);ACTUAL.eval()

def one(spec):
    role,sid,_,profile,layout=spec
    dst=OUT/"scenes"/(sid+".npz")
    if dst.is_file():return
    sc=c.open_world(sid,expected_split=role)
    nb=len(c.BUDGETS);nm=len(METHODS)
    source=np.zeros((nb,nm,4,6));total=np.zeros((nb,6));ns=np.zeros(nb,dtype=np.int64)
    joint_pass=np.zeros((nb,nm,6),dtype=np.int64);single=np.zeros((nb,nm,4,6),dtype=np.int64)
    nonzero=np.zeros((nb,6),dtype=np.int64);clinical=np.zeros((nb,nm,6),dtype=np.int64)
    closure=np.zeros(nm);max_mismatch=np.zeros(3);poc=np.zeros(nb)
    public_checked=False
    with torch.inference_mode():
        for k,b in enumerate(c.BUDGETS):
            eps=c.episodes(sc,b,SEED,profile=profile,layout=layout)
            seen=np.zeros(sc.n_rows,dtype=np.uint8)
            for ep in eps:
                cache=c.NET.condition(ep.context()["inputs"])
                poc[k]+=.5*ep.support_poses
                for st in range(0,len(ep.query_rows),512):
                    idx=ep.query_rows[st:st+512];task=ep.task(idx);pub=task["inputs"]; out,old,x=c.COMP(c.NET,pub,cache)
                    parent=out["parts"];selected=old
                    if THETA is not None:
                        v=(x*THETA[None]).sum(-1);selected=parent+torch.cat((v,-v.sum(1,keepdim=True)),1)
                    if not public_checked:
                        check=ACTUAL(pub,support_cache=ACTUAL.condition(ep.context()["inputs"]))
                        max_mismatch[0]=(check["parts"]-old).abs().max().item()
                        max_mismatch[1]=(check["total"]-out["total"]).abs().max().item()
                        if THETA is not None:
                            frozen=c.NET(pub,support_cache=cache)
                            max_mismatch[2]=(frozen["parts"]-selected).abs().max().item()
                            if not torch.equal(check["total"],frozen["total"]):raise ArithmeticError("Different released totals")
                        if max_mismatch.max()>2e-5:raise ArithmeticError("Mismatch with corresponding release")
                        public_checked=True
                    truth=ep.numeric(idx)[1]
                    y=np.concatenate((truth["source_position_mean_mm"],truth["source_orientation_rotvec_deg"]),axis=-1)
                    ty=np.concatenate((truth["total_position_mean_mm"],truth["total_orientation_rotvec_deg"]),axis=-1)
                    pred_total=out["total"].double().numpy()
                    te=pred_total-ty;total[k]+=np.square(te).sum(0);ns[k]+=len(idx)
                    eligible=np.abs(te)>1e-6
                    nonzero[k]+=eligible.sum(0)
                    for model,part in enumerate((old,parent,selected)):
                        p=part.double().numpy();err=p-y
                        source[k,model]+=np.square(err).sum(0)
                        pass_axes=np.abs(err)<=.2*np.abs(te[:,None,:])
                        single[k,model]+=(pass_axes & eligible[:,None,:]).sum(0)
                        joint_pass[k,model]+=(pass_axes.all(1) & eligible).sum(0)
                        consistent=np.abs(err.sum(1)-te)<1e-6*np.maximum(1.,np.abs(te))
                        clinical[k,model]+=(pass_axes.all(1)&eligible&consistent).sum(0)
                        closure[model]=max(closure[model],np.abs(p.sum(1)-pred_total).max())
                    seen[idx]+=1
            if not np.all(seen==1):raise ValueError("Non-exhaustive query coverage")
    if not np.all(ns==sc.n_rows) or max(closure)>5e-5:raise ValueError("Incorrect row coverage or conservation")
    tmp=dst.with_suffix(".tmp."+str(os.getpid())+".npz")
    np.savez_compressed(tmp,model=sc.model,scene=sid,rows=sc.n_rows,layout=layout,profile=profile,
        ns=ns,source=source,total=total,joint=joint_pass,single=single,coherent_joint=clinical,nonzero=nonzero,
        closure=closure,max_mismatch=max_mismatch,pose_coverage=poc)
    tmp.replace(dst)

def report(specs):
    data={}
    for _,sid,_,_,_ in specs:
        with np.load(OUT/"scenes"/(sid+".npz"),allow_pickle=False) as z:
            for k in z.files:data.setdefault(k,[]).append(z[k])
    d={k:np.stack(v) for k,v in data.items()}
    n=d["ns"];weights=f.macro_weights(d)
    dev_metric=np.sqrt(d["source"].reshape(len(n),len(c.BUDGETS),len(METHODS),4,2,3).sum(-1)/n[:,:,None,None,None])
    src=np.sqrt(np.einsum("i,ibmka->bmka",weights,d["source"]/n[:,:,None,None,None]))
    axes=np.sqrt(np.einsum("i,iba->ba",weights,d["total"]/n[:,:,None]))
    pooled=np.sqrt(d["source"].sum(0)/n.sum(0)[:,None,None,None])
    pooled_total=np.sqrt(d["total"].sum(0)/n.sum(0)[:,None])
    by={}
    for k,b in enumerate(c.BUDGETS):
        by[str(b)]={"sources_axis_rms_model_balanced":src[k].tolist(),"total_axis_rms_model_balanced":axes[k].tolist(),
                    "sources_axis_rms_pooled_rows":pooled[k].tolist(),"total_axis_rms_pooled_rows":pooled_total[k].tolist(),
                    "macro_mean_installation_3vector_rmse_by_method_source_domain": np.einsum("i,imsa->msa",weights,dev_metric[:,k]).tolist(),
                    "joint_pass_count":d["joint"][:,k].sum(0).tolist(),"individual_pass_count":d["single"][:,k].sum(0).tolist(),
                    "nonzero_total_residual_count":d["nonzero"][:,k].sum(0).tolist(),
                    "mean_support_poses":float(weights@d["pose_coverage"][:,k])}
    return {"axes":AXES,"methods":METHODS,"sources":SOURCES,"budgets":list(c.BUDGETS),"selected":json.loads((c.HERE/"development_selection.json").read_bytes())["selected"],
            "source_targets":"world-frame deterministic mean four sources (orientation rotation vector degrees)","test_installations":len(n),"test_models":len(set(d["model"])),
            "distinct_rows":int(n[:,0].sum()),"query_evaluations_per_method":int(n.sum()),
            "support_layout_per_installation":{k:int(v) for k,v in zip(*np.unique(d["layout"],return_counts=True))},
            "profiles_per_installation":{k:int(v) for k,v in zip(*np.unique(d["profile"],return_counts=True))},
            "denominator_of_pointwise_20pct":"absolute frozen total prediction minus true total, same query and axis. For pass-rate auditing only retain abs(total residual)>1e-6 in numerical units, mm or deg.",
            "joint_pass_over_all_methods_all_axes":int(d["joint"].sum()),"joint_pass_also_matching_additive_closure":int(d["coherent_joint"].sum()),
            "max_closure":d["closure"].max(0).tolist(),"max_numerical_difference_old_source_old_total_new_source_against_direct_forward":d["max_mismatch"].max(0).tolist(),"by_support":by}

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=28);args=p.parse_args()
    sr=json.loads((c.HERE/"development_selection.json").read_bytes())
    specs=c.schedule("test");assert len(specs)==427
    (OUT/"scenes").mkdir(parents=True,exist_ok=True)
    reg={"code":c.dh(Path(__file__)),"selection":c.dh(c.HERE/"development_selection.json"),"model":sr["selected_model_sha256"],
         "seed":SEED,"query":"all rows both complementary pose folds at each of six budgets; same held poses, public visibility and layouts across budgets",
         "methods":METHODS,"domains":list(AXES),"rule":"Evaluate once after the candidate is frozen. No tuning.",
         "budgets":list(c.BUDGETS),"source_targets":"four absolute deterministic simulated means","ordered_scenes_sha256":c.sha(str(specs))}
    cfg=OUT/"protocol.json"
    canon=json.loads(json.dumps(reg))
    if cfg.exists() and json.loads(cfg.read_bytes())!=canon:raise ValueError("Frozen test protocol changed")
    c.write(cfg,canon)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,mp_context=mp.get_context("fork")) as pool:
        for j,_ in enumerate(pool.map(one,specs),1):
            if j%50==0:print(j,len(specs),flush=True)
    rec=report(specs);c.write(OUT/"results.json",rec)
    print("Complete",rec["query_evaluations_per_method"],rec["joint_pass_over_all_methods_all_axes"],flush=True)
if __name__=="__main__":main()
