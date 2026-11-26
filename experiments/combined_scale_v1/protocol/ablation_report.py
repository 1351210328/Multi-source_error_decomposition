"""Compare paired development tasks while preserving the distinction between total and part scores."""
from pathlib import Path
from collections import defaultdict
import argparse
import json
import numpy as np
from cohort import put


def summarize(paths, output):
    results=defaultdict(dict)
    for p in paths:
        for l in (p/"results.jsonl").open():
            row=json.loads(l)
            key=(row["scene"],row["frame"],row["profile"],row["budget"],row["seed"])
            if key in results[p.name]:raise ValueError("Duplicated evaluation task")
            results[p.name][key]=row
    sets=[set(rows) for rows in results.values()]
    keys=sorted(set.intersection(*sets))
    if not keys:raise ValueError("No paired episodes")
    groups=defaultdict(list)
    for key in keys:groups[key[1:4]].append(key)
    comparison={}
    for ident,group in groups.items():
        methods={}
        for name,rows in results.items():
            models=defaultdict(list)
            for key in group:
                r=rows[key]
                metrics={k:r[k] for k in ("position_vector_rmse_mm","orientation_geodesic_rmse_deg","cancelling_position_error_mm") if k in r}
                for src,values in r.get("sources",{}).items():
                    for metric,val in values.items():metrics[src+"."+metric]=val
                models[r["model"]].append(metrics)
            fields=next(iter(models.values()))[0]
            methods[name]={f:float(np.mean([np.mean([e[f] for e in episodes]) for episodes in models.values()])) for f in fields}
        comparison["|".join(map(str,ident))]=methods
    put(output,{"matched_episodes":len(keys),"scene_count":len({k[0] for k in keys}),
                "coverage_by_method":{k:len(v) for k,v in results.items()},"macro_by_model":comparison})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--runs",nargs="+",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    summarize(a.runs,a.output)
