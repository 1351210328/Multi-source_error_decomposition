"""Apply predeclared rules on common held-out development queries and export every frozen candidate."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
from fit_consensus import HERE,ROOT,groups,digest,write
sys.path.insert(0,str(ROOT))
from inference.predict import load_model_class
from experiments.world_sources_v4.data.world_data import scene_ids

SOURCE_DIR=HERE.parent/"model"
BASE=ROOT/"experiments/world_sources_v4/model/best.pt"
BUDGETS=(8,16,32,64,128,256)
NAMES=("v4","off","one_sweep_pos_v4ori","two_sweep_pos_v4ori","one_sweep_both","two_sweep_both")
DIRS=((0,1),(1,1),(0,0),(1,0),(0,2),(1,2),(2,3),(2,5),(0,3),(1,3),(0,5),(1,5))

def weight_set():
    old=np.zeros((32,2,13),dtype="f");old[:,:,0]=1
    w1=np.load(HERE/"weights_1.npy");w2=np.load(HERE/"weights_2.npy")
    p1=w1.copy();p2=w2.copy();p1[:,1]=old[:,1];p2[:,1]=old[:,1]
    return [old,np.zeros_like(old),p1,p2,w1,w2]

def init():
    global WEIGHTS,LIMIT
    WEIGHTS=weight_set()
    cfg=json.loads((HERE.parent/"threshold/locked_thresholds.json").read_bytes())
    # Identical float32 tolerance representation to the preregistered extractor's evaluator.
    LIMIT=np.repeat(np.array([cfg["position_threshold_mm"],cfg["orientation_threshold_deg"]],dtype="f"),3)

def step(v4,b,g,w):
    coeff=np.repeat(w[g],3,axis=1)
    main=v4*coeff[:,None,:,0]
    extra=np.zeros_like(v4[:,:3])
    for d,(s,j) in enumerate(DIRS,1):
        extra[:,s]+=b[:,s,:,j]*coeff[:,:,d]
    return main+np.concatenate((extra,-extra.sum(1,keepdims=True)),axis=1)

def scene(path):
    with np.load(path,allow_pickle=False) as z:
        sid=str(z["scene"]);b=int(z["budget"]);raw=z["err"];base=z["delta4"]
        signal=z["bank"];g=groups(z["ctx"]);n=len(raw)
        diff1=step(base,signal,g,WEIGHTS[4]);diff2=step(base,signal,g,WEIGHTS[5])
        d12=diff1.copy();d22=diff2.copy()
        d12[:,:,3:]=base[:,:,3:];d22[:,:,3:]=base[:,:,3:]
        met=[];closure=0.
        total=z["total"]
        for corr in (base,0,d12,d22,diff1,diff2):
            e=raw+corr
            closure=max(closure,float(np.max(np.abs(e.sum(axis=1)-total))))
            hit=np.abs(e)<=LIMIT;ok=hit.all(1)
            met.append(np.r_[np.square(e).sum(0,dtype="d").ravel(),hit.sum(0).ravel(),ok.sum(0),ok.reshape(-1,2,3).all(2).sum(0),ok.all(1).sum()])
        return sid,b,n,np.stack(met),np.square(total).sum(0,dtype="d"),closure

def one_method(allm,nrows):
    by={}
    for b in BUDGETS:
        v=allm[b]/nrows[b]
        by[str(b)]=dict(n=nrows[b],single_axis=v[24:48].reshape(4,6).tolist(),joint_axis=v[48:54].tolist(),source_mse_axis=v[:24].reshape(4,6).tolist(),joint_all_3d=v[54:56].tolist(),joint_all_6d=v[56])
    a=np.mean([allm[b]/nrows[b] for b in BUDGETS],axis=0)
    domain=a[48:54].reshape(2,3).mean(1)
    return dict(primary_joint=float(domain.mean()),domain_joint=domain.tolist(),source_individual_hits=a[24:48].reshape(4,2,3).mean(2).T.tolist(),
        vector_rmse=np.sqrt(a[:24].reshape(4,2,3).sum(2)).T.tolist(),joint_all_3d=a[54:56].tolist(),joint_all_6d=float(a[56]),by_budget=by)

def make_ckpt(name,w):
    obj=torch.load(BASE,weights_only=True,map_location="cpu")
    m=load_model_class(HERE/"code")(**obj["model_kwargs"])
    r=m.load_state_dict(obj["state_dict"],strict=False)
    if r.unexpected_keys or any(not (n.startswith("fixed_head.") or n in ("fixed_mode","consensus_coefficients")) for n in r.missing_keys):raise ValueError(r)
    with torch.no_grad():m.consensus_coefficients.copy_(torch.from_numpy(w))
    obj["state_dict"]=m.state_dict()
    obj["fixed_tolerance_consensus"]={"candidate":name,"training_protocol":digest(HERE/"protocol.json"),"common_selection":digest(HERE/"selection_addendum.json")}
    p=HERE/"candidates"/(name+".pt")
    torch.save(obj,p);return p

def main():
    if Path(sys.executable).parent.parent.name!="genshin":raise ValueError("Use genshin")
    train=json.loads((HERE/"training_receipt.json").read_bytes())
    assert train["cases"]==3013 and train["rows"]==6024995
    paths=sorted((SOURCE_DIR/"cache/development").glob("phys_*.npz"))
    if len(paths)!=433*6:raise ValueError("Incomplete development features")
    nrows=defaultdict(int);sums=defaultdict(lambda:0.);tot=defaultdict(lambda:0.);elig=defaultdict(set);gap=0.
    with ProcessPoolExecutor(max_workers=22,initializer=init) as ex:
        for sid,b,n,v,t,cl in ex.map(scene,paths,chunksize=4):
            if sid in elig[b]:raise ValueError("Duplicate parent")
            elig[b].add(sid);nrows[b]+=n;sums[b]+=v;tot[b]+=t;gap=max(cl,gap)
    if any(v!=865685 for v in nrows.values()) or any(elig[b]!=set(scene_ids("development")) for b in BUDGETS):raise ValueError("Coverage mismatch")
    if gap>3e-5:raise ArithmeticError("Closure lost")
    methods={n:one_method({b:sums[b][i] for b in BUDGETS},nrows) for i,n in enumerate(NAMES)}
    ref=methods["v4"]
    limits=json.loads((HERE.parent/"threshold/locked_thresholds.json").read_bytes())
    levels=np.array([limits["position_threshold_mm"],limits["orientation_threshold_deg"]])
    eps=1e-7;filters={};eligible=[]
    (HERE/"candidates").mkdir(exist_ok=True)
    files={};weights=weight_set()
    for i,name in enumerate(NAMES):
        p=make_ckpt(name,weights[i]);files[name]={"checkpoint":str(p),"sha256":digest(p)}
        m=methods[name];scores=np.array(m["domain_joint"]);hits=np.array(m["joint_all_3d"])
        rms_limit=np.array(ref["vector_rmse"])*np.array([[1.03],[1.01]])+levels[:,None]*np.array([[.05],[.02]])
        checks={"position_sources":(np.array(m["source_individual_hits"])[0]+eps>=np.array(ref["source_individual_hits"])[0]).tolist(),
          "same_axis_by_domain":(scores+eps>=ref["domain_joint"]).tolist(),"all_12_by_domain":(hits+eps>=ref["joint_all_3d"]).tolist(),
          "rmse_limits":(np.array(m["vector_rmse"])<=rms_limit+1e-12).tolist()}
        filters[name]=checks
        if name!="off" and all(np.all(v) for v in checks.values()):
            eligible.append((-scores[0],-hits[0],-scores[1],-hits[1],i,name))
    selected=min(eligible)[-1];shutil.copyfile(files[selected]["checkpoint"],HERE/"best.pt")
    rec=dict(chosen=selected,checkpoint=str(HERE/"best.pt"),checkpoint_sha256=digest(HERE/"best.pt"),eligible=[x[-1] for x in sorted(eligible)],filters=filters,
        train_rows=train["rows"],train_installations=train["cases"],dev_installations=433,dev_record_budget_repeats=sum(nrows.values()),thresholds=levels.tolist(),
        source_ci_order=["position","orientation"],source_order=["installation","joint","payload","unknown"],methods=methods,candidate_files=files,
        programs={p:digest(HERE/p) for p in ("protocol.json","selection_addendum.json","training_receipt.json","evaluate.py","code/model.py")},
        aggregate_total_vector_rmse=np.sqrt(sum(tot.values()).reshape(2,3).sum(1)/sum(nrows.values())).tolist(),max_cached_signed_closure_error=gap)
    write(HERE/"development_selection.json",rec)
    for name,m in methods.items():print(name,m["domain_joint"],m["joint_all_3d"],m["source_individual_hits"][0],flush=True)
    print("Selected",selected,flush=True)
if __name__=="__main__":main()

