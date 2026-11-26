"""Paired installation development comparison of position/angle errors and ablated zero predictions."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import STAGE,write,read,digest,seed_of

def read_panel(tag,preset):
    directory=STAGE/"virtual"/tag/f"development_{preset}"
    meta=read(directory/"finished.json")
    by_id={}
    for sid,h in meta["scene_scores"].items():
        file=directory/"scenes"/(sid+".json")
        if digest(file)!=h: raise ValueError("An archived development scene score changed")
        by_id[sid]=read(file)
    return by_id,meta

def vector(row,truth=False):
    pre="source_signal_" if truth else "source_"
    return [row["total_signal_mm" if truth else "total_mm"],*row[pre+"mm"],
            row["total_signal_deg" if truth else "total_deg"],*row[pre+"deg"]]

def compare(challenger,reference,preset):
    left,lc=read_panel(challenger,preset);right,rc=read_panel(reference,preset)
    if left.keys()!=right.keys():raise ValueError("Different installation cohorts")
    pools=defaultdict(list);subsets=defaultdict(list);closures=[]
    fields=("model","rows","source_sha256","frame","profile","budget","poses")
    for sid in sorted(left):
        a=left[sid];b=right[sid]
        if [a[k] for k in fields]!=[b[k] for k in fields]:raise ValueError("Mismatched deployment conditions")
        vec=np.array([vector(a),vector(b),vector(a,True)])
        pools[a["model"]].append(vec)
        subsets[(a["frame"],a["profile"],a["model"])].append(vec)
        closures.append(a["max_closure"])
    per_model=[np.array(list(pools[k])) for k in sorted(pools)]
    est=np.mean([v.mean(0) for v in per_model],axis=0)
    rng=np.random.default_rng(seed_of(preset,"paired_installs_CI"));reps=2500
    # The 43 catalog models are fixed, with paired resampling of installations separately within each one.
    samples=np.zeros((reps,est.shape[1]),dtype=float)
    for v in per_model:
        draw=rng.integers(0,len(v),size=(reps,len(v)))
        samples+=(v[:,0]-v[:,1])[draw].mean(1)/len(per_model)
    diff=est[0]-est[1];lo,hi=np.quantile(samples,[.025,.975],axis=0)
    zsignal=est[2];labels=("total_mm","installation_mm","joint_mm","payload_mm","unknown_mm","total_deg","installation_deg","joint_deg","payload_deg","unknown_deg")
    strata=defaultdict(list)
    for (frame,profile,model),v in sorted(subsets.items()):
        strata[(frame,profile)].append(np.mean(v,axis=0))
    result={"challenger":challenger,"reference":reference,"preset":preset,"n_rows":lc["rows"],"joint_objective":[lc["model_macro"]["joint_loss"],rc["model_macro"]["joint_loss"]],
        "scope":"same physical support/query rows and candidate-specific public predictions; fixed 43 catalog models, installation-stratified paired bootstrap",
        "max_source_closure":max(closures),"metrics":{k:{"challenger":est[0,i],"reference":est[1,i],"zero_baseline":zsignal[i],"delta":diff[i],"paired95":[lo[i],hi[i]]} for i,k in enumerate(labels)},
        "frame_profile":{f"{fr}/{pr}":{"represented_models":len(v),"metrics":{k:np.mean(v,axis=0)[:,i].tolist() for i,k in enumerate(labels)}} for (fr,pr),v in strata.items()},
        "metric_order_within_frame_profile":["challenger","reference","zero_baseline"],"source_order":lc["source_order"]}
    path=STAGE/"contrasts"/f"{challenger}__{reference}__{preset}.json";write(path,result)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("challenger");p.add_argument("reference");p.add_argument("--preset",default="balanced")
    a=p.parse_args();print(compare(a.challenger,a.reference,a.preset)["metrics"]["total_mm"])

