"""Matched source-level comparisons on the exhaustive pre-existing corpus, with model-level uncertainty."""
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np
from common import digest,read,write
from methods import STAGE,ROOT
def main():
    dec=read(STAGE/"selection/locked.json");folder=STAGE/"standard_replay"/dec["candidate"]
    result=[];receipts={}
    for case in ("development_balanced","test_balanced","test_site_scene","test_site_actual_base"):
        out=folder/case;score=read(out/"finished.json");pairs=out/"source_pairs.json"
        if digest(pairs)!=score["paired_sources_sha256"] or not read(out/"coverage_audit.json")["passed"]:raise ValueError("Incomplete full case")
        receipts[case]=digest(out/"finished.json")
        group=defaultdict(list)
        for model,sid,base,new,base_deg,new_deg in read(pairs):
            group[model].append(np.array([[base,base_deg],[new,new_deg]]))
        x=np.array([np.mean(vals,axis=0) for _,vals in sorted(group.items())])
        n=len(x);rng=np.random.default_rng(15851);resample=rng.integers(n,size=(8000,n));diff=x[:,1]-x[:,0]
        for q,unit in enumerate(("mm","deg")):
            for j,name in enumerate(("installation","joint","payload","unknown","mean_of_four")):
                if j==4:
                    comp=x[:,:,q].mean(-1);d=diff[:,q].mean(-1)
                else:comp=x[:,:,q,j];d=diff[:,q,j]
                avg=comp.mean(0);ci=np.quantile(d[resample].mean(1),[.025,.975])
                result.append(dict(case=case,unit=unit,source=name,models=n,rows=score["rows"],parent=avg[0],selected=avg[1],
                    difference=d.mean(),paired_lo95=ci[0],paired_hi95=ci[1],relative_percent=100*(avg[1]/avg[0]-1)))
    out=STAGE/"reports/standard_source_shifts.csv"
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
    write(STAGE/"reports/standard_contrasts.json",dict(score_sha256=digest(out),inputs=receipts,script=digest(Path(__file__)),rows=len(result)))
if __name__=="__main__":main()

