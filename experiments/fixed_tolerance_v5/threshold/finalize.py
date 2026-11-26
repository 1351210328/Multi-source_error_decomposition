"""Freeze the single pooled absolute position tolerance and independent orientation tolerance."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
DOMAINS=("position_mm","orientation_deg")
AXES=("X_mm","Y_mm","Z_mm","rotX_deg","rotY_deg","rotZ_deg")

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def summary(n,l1,l2,ssd):
    return {"query_evaluations":int(n),
        "mean_residual_vector_length":dict(zip(DOMAINS,(l2/n).tolist())),
        "axis_MAE":dict(zip(AXES,(l1/n).tolist())),
        "axis_RMSE":dict(zip(AXES,np.sqrt(ssd/n).tolist())),
        "vector_RMSE":dict(zip(DOMAINS,np.sqrt(ssd.reshape(2,3).sum(1)/n).tolist()))}

def main():
    p=HERE/"protocol.json"
    reg=json.loads(p.read_bytes());budgets=reg["support_budgets"];nb=len(budgets)
    sums_l1=np.zeros((nb,6));sums_l2=np.zeros((nb,2));sums_sq=np.zeros((nb,6));n=np.zeros(nb,dtype=np.int64)
    per_model={};h={};details=[]
    for s in reg["assignments"]:
        sid=s["physical_id"];file=HERE/"scenes"/(sid+".npz");h[sid]=digest(file)
        with np.load(file,allow_pickle=False) as a:
            e=a["residual"]
            if e.ndim!=3 or e.shape[0]!=nb or e.shape[2]!=6 or not np.isfinite(e).all():raise ValueError("Invalid residual cache")
            if (str(a["profile"]),str(a["layout"]),int(a["query_seed"]))!=(s["profile"],s["layout"],s["seed"]) or a["budgets"].tolist()!=budgets:raise ValueError("Cache disagrees with protocol")
            sq=np.sum(np.square(e),axis=1,dtype=np.float64)
            abs_sum=np.sum(np.abs(e),axis=1,dtype=np.float64)
            row_norms=np.linalg.norm(e.reshape(nb,len(e[0]),2,3),axis=3)
            lens=np.sum(row_norms,axis=1,dtype=np.float64)
            cnt=len(e[0]);n+=cnt;sums_l1+=abs_sum;sums_l2+=lens;sums_sq+=sq
            per_model.setdefault(str(a["model"]),[]).append(np.sqrt(sq.reshape(nb,2,3).sum(2)/cnt))
            details.append([sid,str(a["model"]),cnt,s["profile"],s["layout"],*a["query_row_hashes"].tolist(),h[sid]])
    if not np.all(n==reg["rows_per_budget"]):raise ValueError("Each budget must cover every physical row once")
    pooled=summary(n.sum(),sums_l1.sum(0),sums_l2.sum(0),sums_sq.sum(0))
    avg=pooled["mean_residual_vector_length"]
    macro=np.stack([np.mean(v,axis=0) for v in per_model.values()]).mean(0)
    table=HERE/"cache_manifest.csv"
    with table.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["physical_id","robot_model","rows","profile","layout","query_fold0_sha256","query_fold1_sha256","residual_cache_sha256"]);w.writerows(details)
    receipt={"position_threshold_mm":0.2*avg["position_mm"],"orientation_threshold_deg":0.2*avg["orientation_deg"],
            "fixed_factor":.2,"split":"development","physical_installations":len(details),"robot_models":len(per_model),
            "distinct_rows":int(n[0]),"model_sha256":reg["model_sha256"],"support_and_query_seed":sorted(set(a["seed"] for a in reg["assignments"])),
            "protocol_sha256":digest(p),"cached_rows_manifest_sha256":digest(table),"aggregation_program_sha256":digest(Path(__file__)),
            "aggregate":pooled,"per_budget":{str(b):summary(n[k],sums_l1[k],sums_l2[k],sums_sq[k]) for k,b in enumerate(budgets)},
            "model_macro_vector_RMSE_comparison_only":{str(b):dict(zip(DOMAINS,macro[k].tolist())) for k,b in enumerate(budgets)}}
    lock=HERE/"locked_thresholds.json"
    if lock.exists():
        if json.loads(lock.read_bytes())!=receipt:raise ValueError("Frozen threshold differs")
    else:
        tmp=HERE/("locked_thresholds.tmp."+str(os.getpid()))
        tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False));os.replace(tmp,lock)
    print("Pooled length",avg,"thresholds",receipt["position_threshold_mm"],receipt["orientation_threshold_deg"],"queries",n.sum(),flush=True)

if __name__=="__main__":main()
