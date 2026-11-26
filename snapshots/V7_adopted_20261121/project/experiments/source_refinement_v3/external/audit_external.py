"""Independent macro and intervention calculations from official rows and saved position predictions."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from kr300 import HERE,data,sha
from score_external import METHODS,read,atomic

def direct_mass_pairs(q,m):
    low=np.where(m==4.)[0];high=np.where(m==120.)[0]
    tree=cKDTree(q[high]);match=tree.query_ball_point(q[low],r=1e-9,p=np.inf)
    if any(len(x)>1 for x in match):raise ValueError("Ambiguous raw command join")
    return np.array([[low[j],high[v[0]]] for j,v in enumerate(match) if v],dtype=int)

def main():
    comp=read(HERE/"complete.json");reg=read(HERE/"registration.json")
    lock=read(HERE.parent/"selection/locked.json")
    assert lock["checkpoint_sha256"]==comp["weights_sha256"]==reg["context"]["weights_sha256"]
    code=Path(reg["context"]["code_dir"])
    assert lock["code_files_sha256"]=={f.name:sha(f) for f in code.glob("*.py")}
    assert lock["external_protocol_sha256"]==sha(HERE/"frozen_protocol.json")
    ds=data();indices=read(HERE/"tasks.json")
    tab=pd.concat([pd.read_csv(HERE/"paired_pose_intervals.csv"),pd.read_csv(HERE/"paired_GTPN64.csv")])
    worst=0.;n_comparisons=0;closure=0.;g_delta=0.;paircounts={};exact=0;largest=0.;all_draws=[]
    for workspace in (1,2):
        for method in (*METHODS,"GTPN"):
            a=[];deltas=[]
            for seed in (17,29,41,53,67):
                key=f"w{workspace}_local_known_n64_s{seed}"
                dir=HERE/"gtpn64"/key if method=="GTPN" else HERE/"scores"/key
                fpath=dir/("pred.npz" if method=="GTPN" else method+".npz")
                with np.load(fpath) as f:
                    row=f["ids"];pred=f["pred"][:,:3]
                    if method in ("parent","candidate"):
                        closure=max(closure,float(np.max(np.abs(f["parts"].sum(1)-f["pred"]))))
                    assert np.array_equal(f["support"],indices[key]["support_ids"])
                q=ds["q"][row];mass=ds["mass"][row];obs=ds["observed"][row]
                err=np.abs(pred+ds["nominal"][row]-obs).mean(1)
                # Compute unique posture means using explicit group filters.
                group=ds["group"][row];a.append([err[group==k].mean() for k in sorted(set(group))])
                pairs=direct_mass_pairs(q,mass);l,r=pairs.T
                assert len(l)==indices[key]["paired_exact"]["120.0"]
                paircounts[str(workspace)]=len(l)
                y=obs[r]-obs[l];p=pred[r]-pred[l]
                deltas.append(np.linalg.norm(y-p,axis=1)**2)
                if method=="GTPN":g_delta=max(g_delta,np.linalg.norm(p,axis=1).max())
            t=tab[(tab.workspace==workspace)&(tab["mode"]=="local_known")&(tab.support==64)&(tab.reference==method)]
            for label,val in [("group_balanced_XYZ_MAE",np.array(a).mean()),("paired_delta_vector_RMSE",np.sqrt(np.array(deltas).mean()))]:
                dest=t[t.metric==label].reference_mm.item()
                worst=max(worst,float(abs(dest-val)));n_comparisons+=1
                all_draws.append(dict(workspace=workspace,reference=method,metric=label,independent=float(val),registered=float(dest)))
    for key in indices:
        f=HERE/"scores"/key
        with np.load(f/"candidate.npz") as a,np.load(f/"parent.npz") as b:
            assert np.array_equal(a["ids"],b["ids"])
            eq=np.array_equal(a["pred"],b["pred"]);exact+=int(eq)
            largest=max(largest,float(np.abs(a["pred"]-b["pred"]).max()))
    print("pre-audit tolerances",worst,closure,g_delta,flush=True)
    assert worst<1e-8 and closure<5e-5
    # Batched FP32 kernels can produce a small rounding difference for identical inputs.
    assert g_delta < 16*np.finfo(np.float32).eps
    assert exact==read(HERE/"finished.json")["exact_parent_total_cells"]
    atomic(HERE/"independent_audit.json",dict(candidate=comp["candidate"],n_common_endpoints=n_comparisons,
       maximum_independent_metric_difference_mm=worst,n_exact_pairs=paircounts,registered_primary_closure_six_max_abs=closure,
       GTPN_max_same_q_predicted_load_delta_mm=g_delta,exact_parent_total_across_all_200=exact,max_parent_delta=largest,details=all_draws))
    print("independent physical endpoint arithmetic verified",n_comparisons,worst,paircounts,flush=True)
if __name__=="__main__":main()
