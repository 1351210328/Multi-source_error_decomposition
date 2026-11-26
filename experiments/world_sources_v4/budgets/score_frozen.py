"""Prospectively compare six nested support budgets in world coordinates on held-out development installations."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from world_budget import HERE, ROOT, BUDGETS, LAYOUTS, episodes, open_world, scene_ids
from inference.predict import load_model_class

BUNDLE=ROOT/"experiments/source_refinement_v3/models/inv_v2_delta4_no_gate_e2"
EXPECTED="8c72ad94874319b6c259cdf9ac2443be8f7bfe891e934b538d863d45cd6cb9f1"
PARTITION_SEED=305817
SUPPORT_SEEDS=(149,907)
PROFILES=("full","mixed","position_only")
QUERY_PER_FOLD=40

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
    t=p.with_suffix(".tmp."+str(os.getpid()));t.write_text(json.dumps(v,allow_nan=False));os.replace(t,p)
def start():
    torch.set_num_threads(1)
    global net
    if digest(BUNDLE/"best.pt")!=EXPECTED:raise ValueError("Frozen checkpoint changed")
    pack=torch.load(BUNDLE/"best.pt",weights_only=True,map_location="cpu")
    net=load_model_class(BUNDLE/"code")(**pack["model_kwargs"]);net.load_state_dict(pack["state_dict"]);net.eval()

def numeric_errors(ep):
    qr=ep.query_rows[:QUERY_PER_FOLD];pub,target,_=ep.numeric(qr);ctx=ep.context()["inputs"]
    query=[dict(command_joint_deg=q.tolist(),target_pose=dict(position_mm=p.tolist(),orientation_wxyz=r.tolist()),load_group=t)
           for q,p,r,t in zip(pub["command_joint_deg"],pub["target_position_mm"],pub["target_orientation_wxyz"],pub["load_group"])]
    with torch.inference_mode():pred=net(dict(ctx,query=query))
    total=pred["total"].double().numpy();parts=pred["parts"].double().numpy()
    if not np.all(np.isfinite(total)) or np.abs(parts.sum(1)-total).max()>5e-5:raise ValueError("Invalid frozen prediction")
    t=total[:,:3]-target["total_position_mean_mm"]
    rot=(Rotation.from_rotvec(total[:,3:],degrees=True)*Rotation.from_rotvec(target["total_orientation_rotvec_deg"],degrees=True).inv())
    s=parts[:,:,:3]-target["source_position_mean_mm"];a=parts[:,:,3:]-target["source_orientation_rotvec_deg"]
    return np.r_[np.square(t).sum(),np.square(np.rad2deg(rot.magnitude())).sum(),np.square(s).sum((0,2)),np.square(a).sum((0,2))]

def score(spec):
    sid,dst=spec
    path=Path(dst)/(sid+".json")
    if path.exists():return json.loads(path.read_bytes())
    sc=open_world(sid,expected_split="development");result=[]
    for support_seed in SUPPORT_SEEDS:
        for profile in PROFILES:
            for layout in LAYOUTS:
                for n in BUDGETS:
                    a,b=episodes(sc,n,PARTITION_SEED,profile,layout,support_seed=support_seed)
                    metrics=np.sqrt((numeric_errors(a)+numeric_errors(b))/(QUERY_PER_FOLD*2)).tolist()
                    result.append(dict(profile=profile,layout=layout,n=n,support_seed=support_seed,metrics=metrics,
                        poses=(a.support_poses+b.support_poses)/2))
    rec=dict(model=sc.model,sid=sid,cells=result,queries_per_cell=QUERY_PER_FOLD*2)
    put(path,rec);return rec

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=16);args=p.parse_args()
    if Path(__import__("sys").executable).parent.parent.name!="genshin":raise ValueError("Use genshin")
    # One installation per represented model chosen only from the physical development partition.
    group=defaultdict(list)
    cohort=HERE.parent/"data/world_manifest.jsonl"
    records={v["physical_id"]:v["robot_model"] for v in map(json.loads,cohort.read_bytes().splitlines())}
    for sid in scene_ids("development"):group[records[sid]].append(sid)
    def key(s):return hashlib.sha256(("budget-baseline-v4/"+s).encode()).hexdigest()
    ids=[min(group[m],key=key) for m in sorted(group)]
    out=HERE/"frozen_development";details=out/"scenes";details.mkdir(parents=True,exist_ok=True)
    reg=dict(checkpoint=EXPECTED,source=digest(Path(__file__)),sampler=digest(HERE/"world_budget.py"),
             data=digest(HERE.parent/"data/world_data.py"),cohort=digest(cohort),
             ids=ids,partition_seed=PARTITION_SEED,support_seeds=list(SUPPORT_SEEDS),profiles=list(PROFILES),layouts=list(LAYOUTS),
             budgets=list(BUDGETS),query_rows_per_fold=QUERY_PER_FOLD,weights="one independent installation per robot type, equally weighted",
             note="Development-only pretraining baseline, not final test; same queries, field masks and actual records shared across budgets.")
    cfg=out/"protocol.json"
    if cfg.exists() and json.loads(cfg.read_bytes())!=reg:raise ValueError("Frozen scoring protocol changed")
    put(cfg,reg);started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=start) as workers:
        results=list(workers.map(score,[(sid,str(details)) for sid in ids]))
    aggregation=defaultdict(list)
    for v in results:
        for row in v["cells"]:
            aggregation[row["profile"],row["layout"],row["n"]].append([row["poses"],*row["metrics"]])
    header=["profile","layout","n_support","mean_distinct_support_poses","total_mm","total_deg"]+[k+"_"+unit for unit in ("mm","deg") for k in ("installation","joint","payload","unknown")]
    table=out/"model_macro.csv"
    with table.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header)
        for k,vals in sorted(aggregation.items()):w.writerow([*k,*np.mean(vals,axis=0)])
    put(out/"finished.json",dict(models=len(ids),tasks=len(results)*len(results[0]["cells"])*2,query_rows_per_task=QUERY_PER_FOLD,
         protocol_hash=digest(cfg),table_hash=digest(table),files={p.name:digest(p) for p in details.glob("*.json")},
         seconds=time.monotonic()-started))
    print("Completed",len(ids),"models",time.monotonic()-started,flush=True)
if __name__=="__main__":main()

