"""Fit conservative vector calibration; no test installations may participate in selection."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
import collect as c

FEATURES=24
AXES=("position_mm","orientation_deg")
SOURCES=("installation","joint","payload","unknown")

def rows(role,subset=None):
    ids=list(c.scene_ids(role)) if subset is None else sorted(subset)
    files=[c.HERE/"stats"/role/(k+".npz") for k in ids]
    if not all(p.is_file() for p in files):
        raise ValueError(f"Incomplete {role} statistics: {sum(p.is_file() for p in files)} / {len(files)}")
    data={k:[] for k in ("scene","model","rows","profile","layout","budget","gram","rhs","parent","legacy","total","closure")}
    for file in files:
        with np.load(file,allow_pickle=False) as z:
            if str(z["role"])!=role:raise ValueError("Split mismatch")
            for k in data:data[k].append(z[k])
    return {k:np.stack(v) for k,v in data.items()}

def macro_weights(d):
    models=d["model"]; counts=Counter(models)
    return np.array([1/(len(counts)*counts[m]) for m in models])

def fit(d,weighted):
    w=macro_weights(d)/d["rows"]
    grams=np.einsum("i,iasjk->asjk",w,d["gram"])
    rhs=np.einsum("i,iasj->asj",w,d["rhs"])
    risk=np.einsum("i,ias->as",w,d["parent"])
    totals=np.einsum("i,ia->a",w,d["total"])
    source_w=1/np.maximum(np.sqrt(risk),.02*np.sqrt(totals[:,None])+1e-12) if weighted else np.ones_like(risk)
    gram=np.einsum("as,asij->aij",source_w,grams)
    r=np.einsum("as,asi->ai",source_w,rhs)
    theta=[]
    for g,h in zip(gram,r):
        scale=np.sqrt(np.maximum(np.diag(g),1e-20));correlation=g/scale[:,None]/scale[None,:]
        theta.append(np.linalg.solve(correlation+.01*np.eye(FEATURES),h/scale)/scale)
    return np.array(theta).reshape(2,3,8).astype("float32")

def per_scene(d,theta):
    if isinstance(theta,str):
        sq=d[theta]
    else:
        t=theta.astype("float64").reshape(2,24)
        sq=d["parent"]-2*np.einsum("aj,iasj->ias",t,d["rhs"])+np.einsum("aj,iasjk,ak->ias",t,d["gram"],t)
    if np.min(sq)<-1e-6:raise ArithmeticError("Invalid SSE")
    return np.sqrt(np.maximum(sq,0)/d["rows"][:,None,None])

def macro(a,d,mask=None):
    if mask is None:mask=np.ones(len(a),bool)
    models=d["model"][mask]
    return np.mean([a[mask][models==m].mean(0) for m in sorted(set(models))],axis=0)

def bootstrap(diff,d):
    models=d["model"]
    model_effect=np.stack([diff[models==m].mean(0) for m in sorted(set(models))])
    rng=np.random.default_rng(9221993);n=len(model_effect)
    draw=model_effect[rng.integers(n,size=(2000,n))].mean(1)
    return np.quantile(draw,[.025,.975],axis=0).tolist()

def metric_report(d,options):
    totals=np.sqrt(d["total"]/d["rows"][:,None]);base=per_scene(d,"legacy")
    result={"installations":len(base),"rows":int(d["rows"].sum()),"models":len(set(d["model"])),
            "total":macro(totals,d).tolist(),"closure_roundoff_parent_and_legacy":d["closure"].max(0)[:2].tolist(),"methods":{}}
    for name,est in options.items():
        e=per_scene(d,est);v=macro(e,d);b=macro(base,d)
        rec={"source":v.tolist(),"ratio_to_v3":(v/b).tolist(),"delta_to_v3":(v-b).tolist(),
             "delta_to_v3_robot_cluster_bootstrap_95ci":bootstrap(e-base,d),"source_to_total_ratio":(v/macro(totals,d)[:,None]).tolist()}
        for field in ("budget","profile","layout"):
            by={}
            for val in np.unique(d[field]):
                sel=d[field]==val;by[str(val)]={"scenes":int(sel.sum()),"source":macro(e,d,sel).tolist(),"total":macro(totals,d,sel).tolist()}
            rec["by_"+field]=by
        result["methods"][name]=rec
    return result

def options(train,tr86):
    out={"released_v3":"legacy","frozen_base_without_refinement":"parent"}
    for tag,d in (("86",tr86),("3013",train)):
        for weighted in (False,True):
            name="conserved_"+tag+("_inverse_RMS" if weighted else "_equal")
            out[name]=fit(d,weighted)
    return out

def main():
    target={x["parent"] for x in json.loads(c.REGISTRY.read_bytes())["roles"] if x["role"]=="train"}
    if len(target)!=86:raise ValueError("Registered training parent count differs")
    train=rows("train");dev=rows("development");tr86={k:v[np.isin(train["scene"],list(target))] for k,v in train.items()}
    if len(set(train["scene"]) & set(dev["scene"])):raise ValueError("Training overlaps development")
    opt=options(train,tr86)
    report=metric_report(dev,opt)
    good=[]
    for name,res in report["methods"].items():
        if not name.startswith("conserved_"):continue
        ratio=np.asarray(res["ratio_to_v3"])
        if np.all(ratio<=1):good.append((ratio.max(),ratio.mean(),name))
    selected=min(good)[2] if good else "released_v3"
    for k,v in opt.items():
        if not isinstance(v,str):np.save(c.HERE/(k+".npy"),v,allow_pickle=False)
    rec={"algorithm":"model-macro average of per-installation vector RMSE; units mm / deg (rotation vector). Fixed training-only weighted ridge; 0.01 standardized coordinates. Two world query folds exhaustive per installation, assignments varied by installation, same queries across methods.",
        "axes":AXES,"sources":SOURCES,"protocol":c.dh(c.HERE/"protocol.json"),"parent_checkpoint":c.dh(c.RELEASE),
        "train":{"installations":len(train["rows"]),"rows":int(train["rows"].sum()),"models":len(set(train["model"])),
                 "historical_86_correctly_paired":len(tr86["rows"]),"subset_rows":int(tr86["rows"].sum())},
        "development":report,"selected":selected,"any_all_eight_nonstrict_improvements":bool(good)}
    if good:
        ck=torch.load(c.RELEASE,weights_only=True,map_location="cpu")
        ck["state_dict"]["source_coefficients"]=torch.from_numpy(opt[selected].copy())
        ck["world_source_refinement"]={"version":4,"decision":selected,"source_axes":list(AXES),"protocol_sha256":rec["protocol"]}
        torch.save(ck,c.HERE/"best.pt");rec["selected_model_sha256"]=c.dh(c.HERE/"best.pt")
    else:rec["selected_model_sha256"]=c.dh(c.RELEASE)
    c.write(c.HERE/"development_selection.json",rec)
    print(json.dumps({k:rec[k] for k in ("train","selected","selected_model_sha256")}),flush=True)
    for name,stats in report["methods"].items():print(name,np.round(stats["source"],6).tolist(),flush=True)
if __name__=="__main__":main()
