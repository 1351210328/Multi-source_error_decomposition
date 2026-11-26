"""Paired external scores with pose-group confidence intervals; only measured XYZ is evaluated."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from kr300 import HERE,data,stable,sha
from protocol import get_groups,pair_ids
from score_external import read,atomic,check_lock,METHODS
def metrics(e):
    return (float(np.abs(e).mean()),float(np.sqrt(np.square(e).sum(1).mean())))
def csvwrite(p,rows):
    with p.open("w",newline="") as f:
        v=csv.DictWriter(f,fieldnames=list(rows[0]));v.writeheader();v.writerows(rows)
def summarize():
    chk=check_lock();db=data();tasks=read(HERE/"tasks.json")
    groups=defaultdict(list);rows=[];pair_out=[];max_equal=0.;exact=0;cons={}
    for key,it in tasks.items():
        folder=HERE/"scores"/key;rec=read(folder/"finished.json");assert rec["candidate_sha256"]==chk["weights_sha256"]
        cons[key]=sha(folder/"finished.json");max_equal=max(max_equal,rec["parent_candidate_total_max_absolute"]);exact+=int(rec["parent_total_bitwise_equal"])
        method_rows={};predset={}
        for name in METHODS:
            fn=folder/(name+".npz");assert sha(fn)==rec["method_files"][name]
            with np.load(fn) as f:
                ids=f["ids"];pred=f["pred"][:,:3]
                if not np.array_equal(f["support"],it["support_ids"]):raise ValueError("Mismatched external support")
            truth=db["observed"][ids]-db["nominal"][ids];res=pred-truth
            pre={"workspace":it["workspace"],"mode":it["mode"],"budget":it["budget"],"seed":it["seed"],"method":name}
            for m,mask in [("all",np.ones(len(ids),dtype=bool)),*[(str(v),db["mass"][ids]==v) for v in np.unique(db["mass"][ids])]]:
                mae,rmse=metrics(res[mask]);rows.append({**pre,"mass":m,"rows":int(mask.sum()),"axis_mae_mm":mae,"vector_rmse_mm":rmse})
            id_to_i={v:i for i,v in enumerate(ids)};pair_for_key=pair_ids(db,ids)
            for m,pairs in pair_for_key.items():
                loc=np.array([[id_to_i[i],id_to_i[j]] for i,j in pairs]);l,r=loc.T
                v=pred[r]-pred[l];u=truth[r]-truth[l];dr=v-u
                mae,rmse=metrics(dr);pair_out.append({**pre,"reference_mass_kg":4.0,"mass_kg":m,"n_paired_poses":len(l),"axis_mae_mm":mae,
                   "vector_rmse_mm":rmse,"true_rms_mm":metrics(u)[1],"predicted_rms_mm":metrics(v)[1],"bias_xyz_mm":json.dumps(dr.mean(0).tolist())})
            qq=np.array([i for i,m in enumerate(db["mass"][ids]) if it["mode"]!="middle_mass_transfer" or m not in (4.,120.)])
            gid=db["group"][ids[qq]];uniq,group_ix=np.unique(gid,return_inverse=True)
            mae_by_group=np.bincount(group_ix,weights=np.abs(res[qq]).mean(1))/np.bincount(group_ix)
            # Paired-response bootstrap uses 4->120kg except 4->middle in the held mass endpoint.
            m=max(pair_for_key) if it["mode"]!="middle_mass_transfer" else min(pair_for_key)
            pairs=np.array(pair_for_key[m]);l,r=np.array([[id_to_i[i],id_to_i[j]] for i,j in pairs]).T
            pair_r2=np.square(res[r]-res[l]).sum(1)
            method_rows[name]=(mae_by_group,pair_r2);predset[name]=(len(uniq),len(pairs))
        g=(it["workspace"],it["mode"],it["budget"]);groups[g].append(method_rows)
    ci=[];essential=[]
    for (w,m,b),rep in groups.items():
        rng=np.random.default_rng(int(stable("kr300-ci",w,m,b)[:12],16))
        # Seeds are repeated support draws over the same query postures; fixed given the study.
        # Resample POSTURE clusters jointly across candidate/baselines and both load conditions.
        def extract(k,j):return np.mean([r[k][j] for r in rep],axis=0)
        for j,metric in ((0,"group_balanced_XYZ_MAE"),(1,"paired_delta_vector_RMSE")):
            sample=extract("candidate",j);take=rng.integers(0,len(sample),size=(2000,len(sample)))
            def evaluate(a):
                return (float(a.mean()),a[take].mean(1)) if j==0 else (float(np.sqrt(a.mean())),np.sqrt(a[take].mean(1)))
            cv,cs=evaluate(sample)
            for name in METHODS:
                bv,bs=evaluate(extract(name,j));lo,hi=np.quantile(cs-bs,[.025,.975])
                ci.append({"workspace":w,"mode":m,"support":b,"metric":metric,"reference":name,
                           "n_pose_clusters":len(sample),"candidate_mm":cv,"reference_mm":bv,
                           "candidate_minus_reference_mm":cv-bv,"paired95_low_mm":float(lo),"paired95_high_mm":float(hi)})
                if b==64 and m in ("local_known","middle_mass_transfer","workspace_transfer") and name in ("parent","robust_geometry","physical_gp","set_total"):
                    essential.append(ci[-1])
    csvwrite(HERE/"per_cell_position.csv",rows);csvwrite(HERE/"per_cell_load_response.csv",pair_out);csvwrite(HERE/"paired_pose_intervals.csv",ci)
    atomic(HERE/"finished.json",{"candidate":chk,"tasks":len(tasks),"methods":list(METHODS),"score_cells":len(cons),
              "exact_parent_total_cells":exact,"max_parent_total_delta_all_six":max_equal,"cases_sha256":cons,"selected_rows":essential,
              "only_real_endpoints":"API tracker XYZ; native source, orientation and imputation truth unavailable",
              "confidence_interval":"conditional on these two workspaces and prespecified support draws; paired percentile bootstrap of joint command groups, 2000 replicates",
              "detailed":{x:sha(HERE/x) for x in ("per_cell_position.csv","per_cell_load_response.csv","paired_pose_intervals.csv")}})
    print("Saved external primary",len(tasks),exact,max_equal,flush=True)
if __name__=="__main__":summarize()

