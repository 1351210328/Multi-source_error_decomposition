"""Describe paired changes in the frozen development curve with paired robot-model resampling."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from world_budget import BUDGETS,HERE,LAYOUTS

OUT=HERE/"frozen_development"
METRICS=("total_mm","total_deg","installation_mm","joint_mm","payload_mm","unknown_mm",
         "installation_deg","joint_deg","payload_deg","unknown_deg")

def main():
    reg=json.loads((OUT/"protocol.json").read_bytes())
    done=json.loads((OUT/"finished.json").read_bytes())
    by_model=[]
    for sid in reg["ids"]:
        file=OUT/"scenes"/(sid+".json")
        assert hashlib.sha256(file.read_bytes()).hexdigest()==done["files"][file.name]
        scores={}
        for v in json.loads(file.read_bytes())["cells"]:
            scores.setdefault((v["layout"],v["profile"],v["n"]),[]).append(v["metrics"])
        by_model.append({k:np.mean(a,axis=0) for k,a in scores.items()})
    indices=np.random.default_rng(301921).integers(len(by_model),size=(5000,len(by_model)))
    with (OUT/"paired_budget_changes.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["layout","profile","budget_before","budget_after","metric","before","after",
                    "before_minus_after","paired_bootstrap_low_95","paired_bootstrap_high_95","models_improved","models_tied","n_models"])
        for layout in LAYOUTS:
            for profile in reg["profiles"]:
                arr={n:np.array([m[layout,profile,n] for m in by_model]) for n in BUDGETS}
                for a,b in [(8,64),(64,256),*zip(BUDGETS[:-1],BUDGETS[1:])]:
                    diff=arr[a]-arr[b]
                    ci=np.quantile(diff[indices].mean(axis=1),[.025,.975],axis=0)
                    for j,metric in enumerate(METRICS):
                        w.writerow([layout,profile,a,b,metric,arr[a][:,j].mean(),arr[b][:,j].mean(),diff[:,j].mean(),
                            *ci[:,j],np.sum(diff[:,j]>0),np.sum(diff[:,j]==0),len(by_model)])
if __name__=="__main__":main()

