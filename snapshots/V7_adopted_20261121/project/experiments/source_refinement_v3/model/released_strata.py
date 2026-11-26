"""Summarize published score tables only after the respective held-out receipt exists."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from tools_model import HERE,STAGE,digest,atomic

def read(p):return json.loads(p.read_bytes())
def mm(rows):
    by_parent=defaultdict(list)
    for r in rows:by_parent[(r["model"],r["parent"])].append(r["value"])
    by_model=defaultdict(list)
    for (model,_),vs in by_parent.items():by_model[model].append(np.mean(vs,axis=0))
    return np.mean([np.mean(v,axis=0) for v in by_model.values()],axis=0).tolist()

def table(rows):
    groups=defaultdict(list)
    for r in rows:groups[r["profile"]+"/"+str(r["support"]),r["method"]].append(r)
    result=defaultdict(dict)
    for (case,method),values in groups.items():
        result[case][method]=mm(values)
        result[case]["models"]=len({r["model"] for r in values})
    for v in result.values():
        if "parent" in v and "selected" in v:v["selected_minus_parent_mm"]=(np.array(v["selected"])-np.array(v["parent"])).tolist()
        if "c_delta4" in v:
            v["learned_minus_parent_mm"]=(np.array(v["c_delta4"])-np.array(v["parent"])).tolist()
            v["inverse_minus_learned_mm"]=(np.array(v["selected"])-np.array(v["c_delta4"])).tolist()
    return dict(result)

def main():
    ref=STAGE/"pairs/response_study_v2/blind"
    if not (ref/"finished.json").is_file():raise RuntimeError("Wait for sealed scores")
    rows=[]
    with (ref/"response_by_condition.csv").open() as f:
        for r in csv.DictReader(f):
            if r['mechanism']=="flex" and r['unit']=="mm" and r["source"] in ("payload","unknown"):
                rows.append(r)
    merged=defaultdict(dict);meta={}
    for r in rows:
        k=tuple(r[w] for w in ("profile","support","method","model","parent","frame"))
        merged[k][r["source"]]=float(r["mean_response_rmse"]);meta[k]=r
    converted=[dict(meta[k],value=[x["payload"],x["unknown"]]) for k,x in merged.items()]
    t=table(converted)
    out={"roles":"released independent blind score aggregates only","release_sha":digest(ref/"finished.json"),
         "axes":"payload response and unknown response, mm","maximum_flex_unknown_true_rms":max(float(r["true_signal_rms"]) for r in rows if r["source"]=="unknown"),"central":t}
    complete=STAGE/"comparison/panels/independent_final"
    if (complete/"finished.json").is_file():
        rows=[]
        for f in sorted((complete/"variants").glob("*.json")):
            x=read(f);d=x["metadata"]
            if d["mechanism"]!="flex":continue
            for c in x["cases"]:
                st=c["setting"]
                for n in ("parent","c_delta4","selected"):
                    src=c["methods"][n]["metrics"]["sources"]
                    rows.append(dict(support=st["n_support"],profile=st["profile"],model=d["model"],parent=d["parent"],method=n,
                                      value=[src["payload"]["response_mm"],src["unknown"]["response_mm"]]))
        out["matched_ablation"]=table(rows);out["comparison_release_sha"]=digest(complete/"finished.json")
        for strat,values in t.items():
            for method in ("parent","selected"):
                if np.max(np.abs(np.array(values[method])-out["matched_ablation"][strat][method]))>1e-5:raise AssertionError("Different scoring views")
    atomic(HERE/"runs/selected_blind_strata.json",out)
    print(json.dumps(out,indent=1))
if __name__=="__main__":main()

