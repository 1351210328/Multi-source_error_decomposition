"""Balanced six-budget summaries and model-paired CIs; the selected estimator is fixed before test."""
import numpy as np
import collect as c
import fit as f
from holdout import OUT,METHODS

def main():
    n=[];sources=[];totals=[];models=[]
    for p in sorted((OUT/"scenes").glob("*.npz")):
        with np.load(p,allow_pickle=False) as z:
            n.append(z["ns"]);totals.append(z["total"]);sources.append(z["source"]);models.append(str(z["model"]))
    assert len(n)==427 and (OUT/"results.json").is_file()
    models=np.array(models);d={"model":models};w=f.macro_weights(d)
    ns=np.stack(n);source=np.stack(sources);total=np.stack(totals)
    a=np.sqrt(source.reshape(len(w),6,3,4,2,3).sum(-1)/ns[:,:,None,None,None])
    t=np.sqrt(total.reshape(len(w),6,2,3).sum(-1)/ns[:,:,None])
    rc={"description":"Each budget uses all rows; equal weights across budgets and models, equal parent installation weights per model. Mean of installation-level per-source 3-vector RMSE. Axes [position in mm, rotation vector degrees].",
        "methods":METHODS,"domains":["mm","deg"],"sources":["installation","joint","payload","unknown"],
        "all_budget_mean_source_per_method":np.einsum("i,imsa->msa",w,a.mean(1)).tolist(),
        "all_budget_mean_total":(w@t.mean(1)).tolist(),
        "budgets":[int(b) for b in c.BUDGETS],
        "by_budget_total":np.einsum("i,iba->ba",w,t).tolist(),
        "pooling":"mean over six support sizes per installation, then 2000 model-cluster paired bootstrap draws over represented test models"}
    for i,k in enumerate(METHODS[:2]):
        changes=a[:,:,2]-a[:,:,i]
        rc["selected_minus_"+k+"_95pct_model_cluster_CI"]=f.bootstrap(changes.mean(1),d)
        rc["selected_minus_"+k+"_per_model"]= {str(m): changes[models==m].mean((0,1)).tolist() for m in sorted(set(models))}
    c.write(OUT/"balanced_summary.json",rc);print(rc["all_budget_mean_source_per_method"],rc["all_budget_mean_total"])
if __name__=="__main__":main()
