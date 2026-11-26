import json
import numpy as np
from pathlib import Path
from tools_model import HERE,atomic,digest

def read(p):return json.loads(p.read_bytes())
def extract(data):
    s=data["summary"]
    return dict(flex=[v[0] for v in s["by_mechanism"]["flex"]["response"]],
                flex_orientation_deg=[v[1] for v in s["by_mechanism"]["flex"]["response"]],
                absolute_4source_mean=float(np.array(s["all"]["absolute"])[:,0].mean()),
                absolute_4source_mean_orientation=float(np.array(s["all"]["absolute"])[:,1].mean()),other={m:[v[0] for v in o["response"]] for m,o in s["by_mechanism"].items()})
rows=[]
runs=HERE/"runs"
parent=extract(read(runs/"c_delta4/parent_development.json"));rows.append(dict(method="full-4300",epoch=2,**parent))
for method in ["c_point","c_delta4","c_delta4_no_contrast","c_delta4_payload_only",
               "inv_v2_parent","inv_v2_delta4","inv_v2_point","inv_v2_delta4_no_gate"]:
    for k in [1,2]:
        src=runs/method/f"epoch_{k}_dev.json";ev=read(src);rec=extract(ev)
        ci=read(runs/method/f"epoch_{k}_paired_ci.json")["changes"]["flex"]["difference_ci95_models"]
        fr=read(runs/method/f"epoch_{k}_paired_ci.json")["changes"]["flex"]["fraction_parents_improved"]
        rec.update(method=method,epoch=k,flex_ratios=[v/b for v,b in zip(rec["flex"],parent["flex"])],
                  flex_change_ci_payload=[ci[0][0][2][0],ci[1][0][2][0]],flex_change_ci_unknown=[ci[0][0][3][0],ci[1][0][3][0]],
                  improved_parent_fractions=[fr[0][2][0],fr[0][3][0]],
                  absolute_ratio=rec["absolute_4source_mean"]/parent["absolute_4source_mean"],sha256=digest(runs/method/f"epoch_{k}.pt"))
        rows.append(rec)
atomic(runs/"final_development_v2.json",dict(parent=parent,rows=rows,dev_evidence=True))
for m in rows:
    print(m["method"],m["epoch"],*[round(v,6) for v in m["flex"][2:]],round(m.get("absolute_ratio",1),5),m.get("flex_change_ci_payload",[]),m.get("flex_change_ci_unknown",[]))

