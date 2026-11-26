"""Paired calibration change for a development-frozen challenger, conditioned on the 43 robot models."""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from experiments.world_sources_v4.data.world_data import inventory, scene_ids
from experiments.world_sources_v4.budgets.world_budget import BUDGETS

SEED=913701
REPS=4000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parent=json.loads((HERE/"calibration_parent_bounds.json").read_bytes())
    candidate=json.loads((HERE/"calibration_candidate_bounds.json").read_bytes())
    if parent["threshold_digest"]!=candidate["threshold_digest"] or parent["all_budgets"]["upper_bound_counts"]!=candidate["all_budgets"]["upper_bound_counts"]:
        raise ValueError("Fixed threshold or total-output envelope changed")
    tol=np.array(parent["t_by_axis"])
    cohorts=scene_ids("calibration")
    grouped=defaultdict(list)
    for i,sid in enumerate(cohorts):
        grouped[inventory()[sid]["robot_model"]].append(i)
    nrows=[]
    diffs=[]
    gains=[]
    losses=[]
    for fid in cohorts:
        sets=[]
        for kind in ("parent","candidate"):
            path=HERE/f"calibration_{kind}"/"scenes"/(fid+".npz")
            with np.load(path,allow_pickle=False) as z:
                w=z["source_max_abs"]<=tol
                sets.append(np.concatenate([w, w[:,:,:3].all(2)[:,:,None], w[:,:,3:].all(2)[:,:,None]],axis=-1))
        old,new=sets
        gains.append(np.sum(new&~old,axis=1))
        losses.append(np.sum(old&~new,axis=1))
        diffs.append(np.sum(new.astype(np.int8)-old.astype(np.int8),axis=1))
        nrows.append(new.shape[1])
    nrows=np.array(nrows);diffs=np.stack(diffs)
    gain=np.stack(gains).sum(0);loss=np.stack(losses).sum(0)
    rng=np.random.default_rng(SEED)
    weights=np.zeros((REPS,len(cohorts)),np.int32)
    for ix in grouped.values():
        n=len(ix)
        weights[:,ix]=rng.multinomial(n,np.full(n,1/n),size=REPS)
    boot=np.einsum("rs,sbi->rbi",weights,diffs)/(weights@nrows)[:,None,None]
    raw=diffs.sum(0)/nrows.sum()
    def item(raw,boot,gain,loss):
        per_axis_domain = np.stack((boot[:,:3].mean(1), boot[:,3:6].mean(1)),axis=-1)
        return {"domain_mean_same_axis_4_source_change_pp":(100*np.array([raw[:3].mean(),raw[3:6].mean()])).tolist(),
                "domain_mean_same_axis_4_source_95pct_pp":(100*np.quantile(per_axis_domain,[.025,.975],axis=0).T).tolist(),
                **{"difference_percentage_points":(100*raw).tolist(),"paired_scene_95pct_interval_percentage_points":(100*np.quantile(boot,[.025,.975],axis=0).T).tolist(),
                "parent_failed_candidate_passed":gain.tolist(),"parent_passed_candidate_failed":loss.tolist()}}
    result={"cohort":"calibration","installations":len(cohorts),"robot_models":len(grouped),"distinct_rows":int(nrows.sum()),"metrics":["4 sources on position X","4 sources on position Y","4 sources on position Z","4 sources on orientation X","4 sources on orientation Y","4 sources on orientation Z","12 position conditions on one row","12 orientation conditions on one row"],
            "method":"Paired query differences. Stratified bootstrap with installation as cluster, resampling within each robot type. Same installation weight across all six support budgets.",
            "bootstrap_replicates":REPS,"bootstrap_seed":SEED,"parent_report_sha256":sha(HERE/"calibration_parent_bounds.json"),
            "candidate_report_sha256":sha(HERE/"calibration_candidate_bounds.json"),
            "by_budget":{str(b):item(raw[k],boot[:,k,:],gain[k],loss[k]) for k,b in enumerate(BUDGETS)},
            "all_budgets":item(raw.mean(0),boot.mean(1),gain.sum(0),loss.sum(0))}
    path=HERE/"calibration_comparison.json";temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");os.replace(temp,path)
    print(result["all_budgets"])


if __name__ == "__main__":
    main()
