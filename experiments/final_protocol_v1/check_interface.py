"""Exercise the released schema, support permutation, masks and query independence for each candidate."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from select_model import ROOT,HERE,CANDIDATES,digest
sys.path.insert(0,str(ROOT/"production"))
from cohort import stratified
from fast_scene import load_scene
from inference.predict import FrozenScenePredictor
from audit.training_partitions import verify_completed


def flatten(query):
    fields=[query["total"],*[query["contributions"][k] for k in ("installation","joint","payload","unknown")]]
    return np.array([v for field in fields for key in ("position_mean_mm","orientation_rotvec_deg") for v in field[key]])


def single(name):
    folder=ROOT/"runs"/name;proof=verify_completed(folder)
    model=FrozenScenePredictor(folder/"best.pt");torch.set_num_threads(1)
    m=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
    data=json.loads(m.read_bytes());scenes=stratified(data["entries"],"development",2,3911);result=[]
    for sid in scenes:
        for frame in ("scene","actual_base"):
            native=load_scene(sid,frame,root=Path(data["physical_root"]))
            for profile in ("full","position_only","mixed","load_hidden"):
                public=native.sample_task(n_support=16,n_query=4,seed=67,profile=profile,support_poses=8)["inputs"]
                orig=model.predict(public)
                inverse=dict(public,support=list(reversed(public["support"])))
                changed=model.predict(inverse)
                support_drift=max(float(np.max(np.abs(flatten(x)-flatten(y)))) for x,y in zip(orig["query"],changed["query"]))
                single_query=dict(public,query=public["query"][:1])
                cache=model.condition(public)
                one=model.predict(single_query,support_cache=cache)
                extra=deepcopy(public["query"][-1]);extra["load_group"]="new_unrelated_group_ifc"
                plus=deepcopy(single_query);plus["query"].append(extra)
                plus["load_groups"][extra["load_group"]]={"mass_kg":{"value":1.,"observed_mask":1},"com_flange_mm":{"value":[0.,0.,30.],"observed_mask":1}}
                unrelated=model.predict(plus,support_cache=cache)
                batch=float(max(np.abs(flatten(orig["query"][0])-flatten(one["query"][0])).max(),
                           np.abs(flatten(unrelated["query"][0])-flatten(one["query"][0])).max()))
                result.append({"scene":sid,"frame":frame,"profile":profile,"support_reorder_max":support_drift,
                               "query_or_cache_max":batch,"passed":bool(support_drift==0 and batch<=3e-5)})
    out=HERE/"interface";out.mkdir(exist_ok=True)
    p=out/(name+".json");tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(run=name,checkpoint_sha256=proof["weights_sha256"]["best.pt"],passed=all(r["passed"] for r in result),
              checks=result,script_sha256=digest(Path(__file__)),inference_sha256=digest(ROOT/"inference"/"predict.py"),
              certificate_sha256=digest(ROOT/"inference"/"observability.py")),indent=2)+"\n");tmp.replace(p)


def invoke(name):
    with (ROOT/"logs"/(name+"_interface.log")).open("a") as log:
        subprocess.run([sys.executable,str(Path(__file__)),"--run",name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--run");a=p.parse_args()
    if a.run:single(a.run);raise SystemExit
    active={f"{stage}_{model}_s{s}" for stage,ms in CANDIDATES.items() for model,seeds in ms.items() for s in seeds}
    pending={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while active or pending:
            for name,f in list(pending.items()):
                if f.done():
                    f.result();del pending[name]
            for name in sorted(active):
                if len(pending)>=2:break
                if (HERE/"interface"/(name+".json")).exists():active.remove(name);continue
                if (ROOT/"runs"/name/"finished.json").is_file():
                    pending[name]=pool.submit(invoke,name);active.remove(name)
            if active or pending:time.sleep(15)

