"""Cache frozen predictions and separately keyed source labels on train/development paired episodes."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import time
import torch
from tools_model import STAGE,HERE,ROOT,load_parent,freeze_episode,atomic,digest
sys.path.insert(0,str(STAGE))

_NET=None
def init():
    global _NET
    _NET,_=load_parent()

def collect(job):
    from pairs.dataset import load_pair
    d,seed,folder,small=job;out=Path(folder);variant=d["variant"]
    dest=out/f"{d['role']}_{seed}_{d['parent']}_{variant}.pt"
    if dest.is_file():return 0
    entries=[]
    for frame in ("scene","actual_base"):
        for profile in ("full","mixed","position_only"):
            for budget,poses in ((16,16),(64,32)):
                z=load_pair(d["parent"],variant,frame=frame,profile=profile,n_support=budget,support_poses=poses,n_query=24,seed=seed,episode=0)
                a,b=z["a"],z["b"]
                if any(v["command_joint_deg"]!=w["command_joint_deg"] for v,w in zip(a["inputs"]["query"],b["inputs"]["query"])):raise ValueError("Different paired commands")
                if any("total_position_error_mm" in r for v in (a,b) for r in v["inputs"]["query"]):raise ValueError("Measured query leaked")
                ra=freeze_episode(_NET,a);rb=freeze_episode(_NET,b)
                if ra[0].shape!=(24,4,6) or not torch.isfinite(ra[0]).all() or not torch.isfinite(rb[0]).all():raise ValueError("Invalid parent prediction")
                for v in (ra,rb):
                    if not all(torch.isfinite(item).all() for item in v[:5]):raise ValueError("Nonfinite feature/label")
                entries.append(dict(id=z["episode_id"],parent=d["parent"],variant=variant,mechanism=d["mechanism"],model=d["model"],
                                    frame=frame,profile=profile,budget=budget,seed=seed,a=ra,b=rb))
    if len({e["id"] for e in entries})!=len(entries):raise ValueError("Nonunique raw paired IDs")
    tmp=dest.with_name(dest.name+f".{os.getpid()}tmp");torch.save({"episodes":entries},tmp);tmp.replace(dest)
    return len(entries)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--pilot-mass",action="store_true")
    p.add_argument("--watch",action="store_true");p.add_argument("--workers",type=int,default=8)
    p.add_argument("--dev-seed",type=int,default=307);a=p.parse_args()
    from pairs.dataset import list_pairs
    a.out.mkdir(parents=True,exist_ok=True)
    cache_code={p.name:digest(p) for p in (Path(__file__),HERE/"runtime/allocation.py",HERE/"runtime/model.py",HERE/"tools_model.py")}
    rec=a.out/"source.json"
    if rec.exists() and json.loads(rec.read_bytes())!=cache_code:raise ValueError("Frozen cache implementation changed")
    atomic(rec,cache_code)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
        while True:
            jobs=[];pending=[]
            for role in ("train","development"):
                if a.pilot_mass:
                    parent_map={}
                    for x in list_pairs(role,ready_only=False):
                        parent_map[x["parent"]]=dict(x,variant="mass",mechanism="mass",role=role)
                    pairs=list(parent_map.values())[:(4 if role=="train" else 2)];total=len(pairs)
                else:
                    pairs=list_pairs(role,ready_only=True);total=len(list_pairs(role,ready_only=False))
                for d in pairs:
                    if d["role"]!=role:raise ValueError("Role alias mismatch")
                    for seed in ((103,211) if role=="train" else (a.dev_seed,)):
                        path=a.out/f"{role}_{seed}_{d['parent']}_{d['variant']}.pt"
                        if not path.is_file():jobs.append((d,seed,str(a.out),a.pilot_mass))
                pending.append(total-len(pairs))
            if jobs:
                n=sum(pool.map(collect,jobs,chunksize=1));print("new cache episodes",n,flush=True)
            if not a.watch or sum(pending)==0:break
            time.sleep(12)
    counts={k:len(list(a.out.glob(k+"_*.pt"))) for k in ("train","development")};atomic(a.out/"finished.json",{"counts":counts,"pilot":a.pilot_mass,"ready":not any(pending)})
if __name__=="__main__":main()
