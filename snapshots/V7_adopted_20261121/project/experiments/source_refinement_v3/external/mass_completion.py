"""External controlled mass masking where the original mass label is independently observed."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from kr300 import HERE,RELEASE,data,block,sha
from score_external import atomic,read,check_lock,get_net,portable,validate_inputs

MODELS=("set_parts","reference_839","v012_standard","parent","candidate")
MASKS=("all_hidden","middle_hidden")

def evaluate(arg):
    key,technical,decision=arg
    torch.set_num_threads(1)
    db=data()
    record=read(HERE/"tasks.json")[key]
    w=record["workspace"]
    support=np.array(record["support_ids"])
    # The mass head is scene-level. One public command from the technical bank suffices.
    query=np.flatnonzero((db["ws"]==w)&(db["roles"]=="technical"))[:1]
    module=portable()
    rows=[]
    for mask in MASKS:
        task=validate_inputs(db,support,query,"local_known")
        truth={j:float(v["mass_kg"]["value"]) for j,v in task["load_groups"].items()}
        middle=sorted(truth.values())[1]
        for name,g in task["load_groups"].items():
            if mask=="all_hidden" or truth[name]==middle:g["mass_kg"]=block()
        task=module.prepare(task)
        for method in MODELS:
            model=get_net(method,decision)
            with torch.inference_mode():
                pred=model(task)
                reported,_=module.certify(task,pred,paired=hasattr(model,"paired_load"))
            for name,fields in reported["completion"]["load_groups"].items():
                out=fields["mass_kg"];value=out["completed_value"];status=out["status"]
                if isinstance(status,list):status=status[0]
                if value is not None:
                    value=float(value)
                    assert np.isfinite(value)
                if status=="observed":assert abs(truth[name]-value)<1e-5
                if status=="unresolved":assert value is None
                rows.append(dict(workspace=w,budget=len(support),seed=record["seed"],mask=mask,
                       method=method,group=name,true_kg=truth[name],status=status,published_kg=value,
                       absolute_error_kg=None if value is None else abs(value-truth[name])))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["technical","formal"]);p.add_argument("--workers",type=int,default=4)
    args=p.parse_args();technical=args.mode=="technical"
    decision={"weights_sha256":sha(RELEASE/"best.pt"),"checkpoint":str(RELEASE/"best.pt"),"code_dir":str(RELEASE/"code")} if technical else check_lock()
    keys=[k for k,v in read(HERE/"tasks.json").items() if v["mode"]=="local_known"]
    if technical:keys=["w1_local_known_n8_s17","w2_local_known_n64_s17"]
    with ProcessPoolExecutor(args.workers) as pool:
        results=[r for batch in pool.map(evaluate,[(k,technical,decision) for k in keys]) for r in batch]
    name="technical_mass_completion" if technical else "mass_completion"
    target=HERE/(name+".csv")
    with target.open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=results[0]);w.writeheader();w.writerows(results)
    stats=[]
    for method in MODELS:
        for mask in MASKS:
            applicable=[r for r in results if r["method"]==method and r["mask"]==mask and r["status"]!="observed"]
            published=[r for r in applicable if r["status"]=="imputed"]
            stats.append(dict(method=method,mask=mask,hidden_group_instances=len(applicable),
                 published_group_instances=len(published),unresolved=len(applicable)-len(published),
                 mae_only_for_published_kg=None if not published else np.mean([r["absolute_error_kg"] for r in published])))
    atomic(HERE/(name+".json"),dict(details_sha256=sha(target),native_public_values=True,candidate_sha256=decision["weights_sha256"],results=stats))
    print(name,len(rows) if (rows:=results) else 0,flush=True)
if __name__=="__main__":
    main()
