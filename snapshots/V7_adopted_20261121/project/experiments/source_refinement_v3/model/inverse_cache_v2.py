"""Compute a deployment-compatible nonlinear basis from each side's public inputs only."""
import concurrent.futures
import os
import sys
import time
from pathlib import Path
import torch
from tools_model import HERE,STAGE,atomic,digest
sys.path[:0]=[str(HERE/"inverse_runtime_v2"),str(STAGE)]
from nonlinear_load import candidate
from pairs.dataset import load_pair,list_pairs,split_complete

def generate(job):
    row,seed=job
    dst=HERE/"inverse_cache_v2"/f"{row['role']}_{seed}_{row['variant']}.pt"
    if dst.is_file():return 0
    result={}
    dummy=torch.zeros(1)
    for frame in ("scene","actual_base"):
        for profile in ("full","mixed","position_only"):
            for budget,poses in ((16,16),(64,32)):
                task=load_pair(row['parent'],row['variant'],frame=frame,profile=profile,n_support=budget,support_poses=poses,n_query=24,seed=seed,episode=0)
                val=[]
                for side in ("a","b"):
                    data=task[side]["inputs"]
                    z,ev=candidate(data,dummy)
                    if z.shape!=(24,6) or ev.shape!=(3,) or not torch.isfinite(z).all() or not torch.isfinite(ev).all():raise ArithmeticError("Invalid public projection")
                    val.append((z,ev))
                result[task['episode_id']]=val
    assert len(result)==12
    tmp=dst.with_name(dst.name+f".{os.getpid()}tmp")
    torch.save(result,tmp);tmp.replace(dst)
    return 12

def main():
    torch.set_num_threads(1)
    folder=HERE/"inverse_cache_v2";folder.mkdir(exist_ok=True)
    spec={s.name:digest(s) for s in (Path(__file__),HERE/"inverse_runtime_v2/nonlinear_load.py")}
    import json
    if (folder/"spec.json").is_file() and json.loads((folder/"spec.json").read_bytes())!=spec:raise ValueError("Physical projection changed")
    atomic(folder/"spec.json",spec)
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        while True:
            jobs=[]
            for role,seeds in (("train",(103,211)),("development",(397,))):
                for row in list_pairs(role,ready_only=True):
                    for seed in seeds:
                        if not (folder/f"{role}_{seed}_{row['variant']}.pt").is_file():jobs.append((row,seed))
            if jobs:print("episodes written",sum(pool.map(generate,jobs)),flush=True)
            if all(split_complete(r) for r in ("train","development")) and not jobs:break
            if not jobs:time.sleep(8)
    atomic(folder/"done.json",dict(files=len(list(folder.glob("*.pt"))),roles=["train","development"]))
if __name__=="__main__":main()

