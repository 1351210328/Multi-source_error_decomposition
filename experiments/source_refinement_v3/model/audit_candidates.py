"""Preserve native parent/method contrasts and stratified pair-source confidence intervals."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from tools_model import HERE,STAGE,atomic,digest

def read(p):return json.loads(p.read_bytes())

def compare(base,method,mech):
    rb={r["id"]:r for r in base["cells"] if r["mechanism"]==mech}
    rm={r["id"]:r for r in method["cells"] if r["mechanism"]==mech}
    if rb.keys()!=rm.keys():raise ValueError("Different matched native episodes")
    grouping=defaultdict(list)
    for eid,r in rb.items():
        n=rm[eid]
        if (r["model"],r["parent"])!=(n["model"],n["parent"]):raise ValueError("Changed physical parent")
        b=np.array([r["response"],r["absolute"]]);a=np.array([n["response"],n["absolute"]])
        grouping[r["model"],r["parent"]].append([b,a])
    model=defaultdict(list)
    for (m,p),v in grouping.items():model[m].append(np.mean(v,axis=0))
    vs=[np.asarray(model[m]) for m in sorted(model)]
    means=np.mean([x.mean(0) for x in vs],axis=0)
    # For a catalog with few or just one installation per model the model is
    # the independent unit for a broader catalog, not a repeat or query pose.
    per_model=np.stack([x.mean(0) for x in vs]);rng=np.random.default_rng(40310)
    n=len(per_model);indices=rng.integers(n,size=(3000,n))
    bootstrap=(per_model[:,1]-per_model[:,0])[indices].mean(1)
    lo,hi=np.quantile(bootstrap,[.025,.975],axis=0)
    diff=means[1]-means[0]
    per_parent=np.stack([np.mean(v,axis=0) for v in grouping.values()])
    return {"parents":len(grouping),"models":n,"episodes":len(rb),"base":means[0].tolist(),"method":means[1].tolist(),
            "difference":diff.tolist(),"difference_ci95_models":[lo.tolist(),hi.tolist()],
            "fraction_parents_improved":(per_parent[:,1]<per_parent[:,0]).mean(0).tolist(),
            "array_order":"response/absolute, then four source IDs, then mm/deg",
            "interval":"paired model-level bootstrap; same two or more supports/frames/levels in the installation always travel together"}

def main():
    spec=read(HERE/"initial_candidates.json");records=[]
    for n in spec["methods"]:
        run=HERE/"runs"/n;base=read(run/"parent_development.json")
        for k in spec["candidate_epochs"]:
            f=run/f"epoch_{k}_dev.json";r=read(f)
            changes={mech:compare(base,r,mech) for mech in r["summary"]["by_mechanism"]}
            path=run/f"epoch_{k}_paired_ci.json"
            atomic(path,{"name":n,"epoch":k,"development_sha256":digest(f),"changes":changes})
            records.append({"name":n,"epoch":k,"checkpoint_sha256":digest(run/f"epoch_{k}.pt"),"changes":changes})
    atomic(HERE/"runs/registered_development_summary.json",{"candidates":records})
if __name__=="__main__":main()
