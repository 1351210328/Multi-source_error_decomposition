"""Method-native common-test scorecards. Physical installations stay together for uncertainty estimates."""
import argparse
from collections import defaultdict
from functools import lru_cache
import csv
from pathlib import Path
import numpy as np
from common import digest,read,write
from methods import STAGE

def flat(row):
    scores=row["metrics"]
    result={"total."+key:value for key,value in scores.items() if key!="sources"}
    for name,stats in scores["sources"].items():
        result.update({name+"."+key:value for key,value in stats.items()})
    if "maximum_total_difference_from_parent" in row:result["max_total_difference"]=row["maximum_total_difference_from_parent"]
    return result

def profile_labels(x):
    return ("all","mechanism="+x["mechanism"],"frame="+x["frame"],"profile="+x["profile"],"support="+str(x["n_support"]),
            "mechanism="+x["mechanism"]+"/profile="+x["profile"],"mechanism="+x["mechanism"]+"/support="+str(x["n_support"]))

def collapse(cases):
    by_parent=defaultdict(list)
    for (model,parent,_mechanism),values in cases.items():by_parent[model,parent].append(np.mean(values))
    by_model=defaultdict(list)
    for (model,_parent),vals in by_parent.items():by_model[model].append(np.mean(vals))
    return {m:float(np.mean(vals)) for m,vals in by_model.items()}

@lru_cache(maxsize=64)
def resampling_weights(n):
    rng=np.random.default_rng(42139);indices=rng.integers(n,size=(4000,n))
    return np.stack([np.bincount(row,minlength=n) for row in indices]).astype(float)/n

def comparison(values,reference):
    if set(values)!=set(reference):raise ValueError("Unmatched comparator or reference populations")
    keys=sorted(values);x=np.array([values[k] for k in keys]);y=np.array([reference[k] for k in keys])
    if len(keys)>1:
        ci=np.quantile(resampling_weights(len(keys))@(x-y),[.025,.975]).tolist()
    else:ci=None
    return dict(own=float(x.mean()),reference=float(y.mean()),difference=float((x-y).mean()),difference_ci95_models=ci,models=len(keys))

def main():
    c=argparse.ArgumentParser();c.add_argument("--path",required=True,type=Path);a=c.parse_args();out=a.path
    finished=read(out/"finished.json");panel=read(out/"protocol.json");scores=defaultdict(lambda:defaultdict(list))
    complete=defaultdict(lambda:np.zeros(3));stats=defaultdict(set);reference_common=defaultdict(dict)
    for name,receipt_hash in finished["receipts"].items():
        proof=out/"receipts"/(name+".json");summary=out/"variants"/(name+".json")
        if digest(proof)!=receipt_hash or digest(summary)!=read(proof)["scores_sha256"]:raise ValueError("Scoring receipt changed")
        content=read(summary)
        for case in content["cases"]:
            x=case["setting"];group=(x["model"],x["parent"],x["mechanism"]);methods=case["methods"]
            refs={k:flat(v) for k,v in methods.items() if k in ("parent","selected")}
            if "parent" not in refs:raise ValueError("Frozen full parent is required")
            for method,data in methods.items():
                metrics=flat(data)
                for subset in profile_labels(x):
                    for metric,value in metrics.items():
                        if metric.endswith(("true_response_mm","true_response_deg")) or metric=="max_total_difference":continue
                        k=subset,method,metric;scores[k][group].append(value);stats[k].add(case["episode_id"])
                        for ref,rv in refs.items():
                            if metric not in rv:continue
                            kr=subset,method,metric,ref
                            reference_common[kr].setdefault(group,[]).append(rv[metric])
                    for field,n in data["completion_count_estimated_sse"].items():complete[subset,method,field]+=n
    totals=[];ci=[]
    for (subset,method,metric),values in sorted(scores.items()):
        a1=collapse(values);n=len(stats[subset,method,metric]);nr=len({(g[0],g[1]) for g in values})
        totals.append(dict(subset=subset,method=method,metric=metric,model_macro=float(np.mean(list(a1.values()))),models=len(a1),parents=nr,tasks=n))
        for ref in ("parent","selected"):
            k=subset,method,metric,ref
            if k in reference_common:
                b=collapse(reference_common[k])
                ci.append(dict(subset=subset,method=method,metric=metric,compared_to=ref,**comparison(a1,b)))
    outputs={"macro":totals,"paired_model_bootstrap":ci,"completion":[]}
    for (subset,method,field),(n,est,ss) in sorted(complete.items()):
        outputs["completion"].append(dict(subset=subset,method=method,field=field,missing_count=int(n),published_estimates=int(est),
            estimated_fraction=float(est/n) if n else None,conditional_rmse=float(np.sqrt(ss/est)) if est else None))
    for key,rows in outputs.items():
        if not rows:continue
        with (out/(key+".csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary=dict(input_receipt=digest(out/"finished.json"),source_sha256=digest(Path(__file__)),number_methods=len(panel["included_methods"]),
        quantity="mean 3D query-vector RMS per matched episode, then mechanisms/parents/model type equally weighted; angles in deg",
        comparisons="the comparator and reference use identical evaluable settings for each field; raw point estimates may have different populations for orientation",
        ci="paired robot-model cluster bootstrap, all within-model parents travel together, 4000 draws",
        scorecards={k:digest(out/(k+".csv")) for k,v in outputs.items() if v})
    write(out/"summary_receipt.json",summary);print(len(totals),len(ci),summary["number_methods"],flush=True)
if __name__=="__main__":main()

