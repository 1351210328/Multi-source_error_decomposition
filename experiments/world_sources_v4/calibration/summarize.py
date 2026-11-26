"""Produce row-pooled empirical CDF points and percentile tables from the fixed calibration predictions."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
from score import AXES,HERE,LIMIT,PROFILES,SOURCES,atomic,digest

def main():
    proto=json.loads((HERE/"protocol.json").read_bytes())
    assignments=proto["assignments"]
    arrays=[];boundaries=[];field_counts={};per_model=Counter();per_profile=Counter()
    hashes={};max_gap=0
    for sid,n,layout,prof in assignments:
        p=HERE/"scenes"/(sid+".npz");hashes[p.name]=digest(p)
        with np.load(p,allow_pickle=False) as r:
            e=r["errors"]
            if e.shape[1:]!=(4,3) or not np.isfinite(e).all() or np.any(e<0):raise ValueError("Invalid errors")
            arrays.append(e);boundaries.append((n,layout,prof,len(e)));per_model[str(r["model"])]+=1;per_profile[prof]+=1
            max_gap=max(max_gap,r["max_gap"].item())
            for m in json.loads(r["masks"].item()):
                for k,(n_obs,n_total) in m.items():
                    c=field_counts.setdefault(prof,{}).setdefault(k,[0,0]);c[0]+=n_obs;c[1]+=n_total
    errors=np.concatenate(arrays)
    if not np.array_equal(np.sum([b[3] for b in boundaries]),len(errors)):raise ValueError("Wrong row count")
    ranges=(("all",[True]*len(arrays)),*[(s,[v[2]==s for v in boundaries]) for s in PROFILES])
    points=[];rates=[]
    for profile,include in ranges:
        ix=np.repeat(include,[b[3] for b in boundaries]);a=errors if profile=="all" else errors[ix]
        passed=a<=LIMIT
        def rate(s,axis,test):
            count=int(np.count_nonzero(test))
            rates.append([profile,s,axis,len(a),count,count/len(a)])
        for k,src in enumerate(SOURCES):
            for j,axis in enumerate(AXES):
                axis_error=a[:,k,j]
                points.append([profile,src,axis,len(a),*np.quantile(axis_error,[.5,.9,.95]).tolist()])
                rate(src,axis,passed[:,k,j])
            rate(src,"all_XYZ",passed[:,k,:].all(1))
            for key,vals in [("max_abs_XYZ",a[:,k,:].max(1)),("vector_norm_XYZ",np.linalg.norm(a[:,k,:],axis=1))]:
                points.append([profile,src,key,len(a),*np.quantile(vals,[.5,.9,.95]).tolist()])
        for j,axis in enumerate(AXES):rate("all_four",axis,passed[:,:,j].all(1))
        rate("all_four","all_XYZ",passed.all((1,2)))
    names=("pass_rates.csv","absolute_error_quantiles_mm.csv")
    for name,header,rows in zip(names,[
        ["profile","source_scope","world_axis_scope","rows","passing_rows","pass_fraction_le_0p2_mm"],
        ["profile","source","axis_or_derived_quantity","rows","P50_mm","P90_mm","P95_mm"]],[rates,points]):
        with (HERE/name).open("w",newline="") as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    cellcounts=Counter((n,lay,prof) for n,lay,prof,_ in boundaries)
    if max(cellcounts.values())-min(cellcounts.values())>1:raise ValueError("Unbalanced assigned conditions")
    row_profile={k:int(np.sum([v[3] for v in boundaries if v[2]==k])) for k in PROFILES}
    rec=dict(installation_count=len(assignments),robot_models=len(per_model),rows=len(errors),max_position_closure_mm=max_gap,
             role="Calibration descriptive empirical statistics; held aside from this development decision.",
             per_model_installations=per_model,per_profile_installations=per_profile,per_profile_rows=row_profile,
             per_cell_installations={"/".join(map(str,k)):v for k,v in cellcounts.items()},
             fold_masks_observed_and_entries=field_counts,model=proto["model"],protocol_sha256=digest(HERE/"protocol.json"),
             files={n:digest(HERE/n) for n in names},per_installation_npz=hashes,summary_program=digest(Path(__file__)))
    atomic(HERE/"receipt.json",rec)
    print("complete",len(assignments),len(per_model),len(errors),flush=True)

if __name__=="__main__":main()

