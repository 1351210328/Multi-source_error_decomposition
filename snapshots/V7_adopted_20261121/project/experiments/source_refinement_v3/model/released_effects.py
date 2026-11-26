"""Report every mechanism on the already-released independent response score table."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
from tools_model import STAGE,HERE,atomic,digest
from released_strata import mm
d=STAGE/"pairs/response_study_v2/blind"
assert (d/"finished.json").is_file()
with (d/"response_by_condition.csv").open() as f:rows=list(csv.DictReader(f))
g=defaultdict(list)
for r in rows:
    g[r["mechanism"],r["source"],r["unit"],r["method"]].append(dict(r,value=[float(r[k]) for k in ("mean_response_rmse","mean_point_rmse","true_signal_rms")]))
out=[]
for m,s,u,_ in sorted(g):
    if _!="parent":continue
    p,q=(np.array(mm(g[m,s,u,method])) for method in ("parent","selected"))
    out.append(dict(mechanism=m,source=s,unit=u,models=len({r["model"] for r in g[m,s,u,"parent"]}),
                    response=[p[0],q[0],q[0]-p[0]],point=[p[1],q[1],q[1]-p[1]],true_response=p[2]))
atomic(HERE/"runs/selected_blind_all_sources.json",dict(release_sha=digest(d/"finished.json"),fields="parent,selected,selected minus parent",rows=out))
for rec in out:
    if rec["unit"]=="mm":print(rec["mechanism"],rec["source"],*[round(float(v),5) for v in rec["response"]],round(rec["point"][2],5))

