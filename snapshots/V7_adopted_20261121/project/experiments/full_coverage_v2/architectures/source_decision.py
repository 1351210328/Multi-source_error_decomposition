"""Summarize prespecified installation-level effects and apply the registered admission rule."""
from collections import defaultdict,Counter
import json
from pathlib import Path
import numpy as np

SRC=Path(__file__).resolve().parent/"source_posterior"
PROFILE={"mixed","load_hidden","scene_hidden"}
SOURCES=("installation","joint","payload")


def summarize(rows):
    by=defaultdict(list)
    for r in rows:by[r["scene"]].append(r)
    out={}
    for metric in rows[0]["base"]:
        per={}
        for name,rs in by.items():
            vals=[float(np.mean([r[k][metric] for r in rs])) for k in ("base","new")]
            per[name]=dict(base=vals[0],new=vals[1],change=vals[1]-vals[0])
        bm,cm=(np.mean([row[k] for row in per.values()]) for k in ("base","new"))
        diff=[r["change"] for r in per.values()]
        entry={"base":float(bm),"candidate":float(cm),"absolute_change":float(cm-bm),
               "lower_better_scenes":sum(v<0 for v in diff),"delta_quantiles":np.quantile(diff,[0,.25,.5,.75,1]).tolist(),
               "per_scene":per}
        if metric.endswith("_mm") or metric=="objective":
            entry["relative_ratio"]=float(cm/bm) if bm>1e-10 else None
        out[metric]=entry
    return out

def completions(rows,side):
    stats=defaultdict(Counter)
    for row in rows:
        for name,items in row["completion_"+side].items():stats[name].update(items)
    return {k:{"missing_labels":v["count"],"imputed":v["estimated"],
               "coverage":v["estimated"]/max(v["count"],1),
               "rmse_given_imputed":float(np.sqrt(v["squared_error_sum"]/v["estimated"])) if v["estimated"] else None,
               "mae_given_imputed":v["abs_error_sum"]/v["estimated"] if v["estimated"] else None,
               "unresolved_numeric":v["numeric_unresolved"]} for k,v in stats.items()}

def main():
    ctl=json.loads((SRC/"algebra_and_real.json").read_bytes());result={}
    plan=json.loads((SRC/"DEVELOPMENT_PLAN.json").read_bytes())
    for panel in ("A","B"):
        src=json.loads((SRC/("development_"+panel+".json")).read_bytes())
        rows=src["rows"]
        assert len(rows)==240 and set(r["scene"] for r in rows)==set(plan["development_"+panel])
        useful=[r for r in rows if r["profile"] in PROFILE]
        total=summarize(useful)
        ratios=[total[s+"_mm"]["relative_ratio"] for s in SOURCES]
        good=float(np.mean(ratios))<=.98 and max(ratios)<=1.02 and all(total[k]["relative_ratio"]<=1.01 for k in ("total_mm","unknown_mm","objective"))
        delta=[r["maximum_control_delta"] for r in rows if r["maximum_control_delta"] is not None]
        act=[r for r in useful if r["diagnostics"]["reason"]=="support_conditioned"]
        timing={k:dict(median_s=float(np.median([r["seconds"][k] for r in act])),
                    p90_s=float(np.quantile([r["seconds"][k] for r in act],.9))) for k in ("base","new")}
        result[panel]=dict(informative_design_tasks=len(useful),active_tasks=len(act),fraction_activated=len(act)/len(useful),
                     geographic_scope="distinct frozen physical installations",physical_source_mean_ratio=float(np.mean(ratios)),
                     eligible_by_registered_rule=good,worst_control_delta=max(delta,default=0.),
                     summary=total,all_profiles_summary=summarize(rows),
                     by_profile={p:summarize([r for r in rows if r["profile"]==p]) for p in sorted({r["profile"] for r in rows})},
                     completion={"base":completions(useful,"base"),"new":completions(useful,"new")},
                     timing_active=timing)
    ready=all(x["eligible_by_registered_rule"] for x in result.values())
    report=dict(panels=result,real_development=ctl["real_development"],ready_for_full_training=ready,
                decision="eligible" if ready else "retain as negative development result; do not launch a full-training candidate")
    (SRC/"decision.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    for p,d in result.items():
        print(p,"eligible",d["eligible_by_registered_rule"],"normalized_physical",d["physical_source_mean_ratio"],
              "active",d["active_tasks"],"runtime",d["timing_active"],"controls",d["worst_control_delta"])
        print([(k,round(d["summary"][k]["base"],6),round(d["summary"][k]["candidate"],6),d["summary"][k]["lower_better_scenes"]) for k in
               ("installation_mm","joint_mm","payload_mm","unknown_mm","total_mm","total_deg","objective")])
        print([(k,x["rmse_given_imputed"],d["completion"]["new"][k]["rmse_given_imputed"]) for k,x in d["completion"]["base"].items()])
    print("FULL_TRAINING",ready)

if __name__=="__main__":main()

