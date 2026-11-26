"""Capture signed frozen-model errors on every development record at six support budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
V4=PROJECT/"experiments/world_sources_v4"
MODEL=V4/"model"
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(MODEL))
import collect as c
from inference.predict import load_model_class
from experiments.world_sources_v4.budgets.world_budget import BUDGETS,open_world,scene_ids,episodes
from experiments.world_sources_v4.data.world_data import inventory

EXPECTED="2542e64361c7e7642ca4036b9669e329fc5c6388acd2844a83a1e2eb072ebcb5"
# Explicitly bind the world-v4 development partition/visibility randomization.
QUERY_CHUNK=512

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_dict(path,value):
    tmp=path.with_suffix(".tmp."+str(os.getpid()))
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(tmp,path)

def init():
    torch.set_num_threads(1)
    global model
    ckpt=MODEL/"best.pt"
    if digest(ckpt)!=EXPECTED:raise ValueError("Baseline model changed")
    obj=torch.load(ckpt,weights_only=True,map_location="cpu")
    model=load_model_class(MODEL/"code")(**obj["model_kwargs"])
    model.load_state_dict(obj["state_dict"],strict=True)
    model.eval()

def run_scene(spec):
    sid,profile,layout,seed=spec
    out=HERE/"scenes"/(sid+".npz")
    if out.exists():return
    scene=open_world(sid,"development")
    residual=np.full((len(BUDGETS),scene.n_rows,6),np.nan,dtype=np.float64)
    source_max_abs=np.empty_like(residual)
    fold_hashes=[]
    with torch.inference_mode():
        for b,budget in enumerate(BUDGETS):
            folds=episodes(scene,budget,seed,profile,layout)
            current=[]
            for e in folds:
                ids=np.asarray(e.query_rows,dtype="<i4")
                current.append(hashlib.sha256(ids.tobytes()).hexdigest())
                public=e.context()["inputs"];cache=model.condition(public)
                for start in range(0,len(ids),QUERY_CHUNK):
                    rows=ids[start:start+QUERY_CHUNK]
                    features,y,_=e.numeric(rows)
                    q=[dict(command_joint_deg=j.tolist(),target_pose=dict(position_mm=p.tolist(),orientation_wxyz=r.tolist()),load_group=g)
                       for j,p,r,g in zip(features["command_joint_deg"],features["target_position_mm"],features["target_orientation_wxyz"],features["load_group"])]
                    pred=model(dict(public,query=q),support_cache=cache)
                    total_truth=np.column_stack((y["total_position_mean_mm"],y["total_orientation_rotvec_deg"]))
                    mean_truth=np.concatenate((y["source_position_mean_mm"],y["source_orientation_rotvec_deg"]),axis=-1)
                    if not np.isnan(residual[b,rows]).all():raise ValueError("Duplicate physical query")
                    residual[b,rows]=pred["total"].double().numpy()-total_truth
                    source_max_abs[b,rows]=np.abs(pred["parts"].double().numpy()-mean_truth).max(axis=1)
            if b==0:fold_hashes=current
            if current!=fold_hashes:raise ValueError("Different physical queries across budgets")
    if not np.isfinite(residual).all() or not np.isfinite(source_max_abs).all():raise ValueError("Incomplete query coverage")
    tmp=out.with_name(out.stem+".tmp.npz")
    np.savez_compressed(tmp,residual=residual,source_max_abs=source_max_abs,budgets=BUDGETS,query_seed=seed,
                        layout=layout,profile=profile,model=scene.model,query_row_hashes=fold_hashes)
    os.replace(tmp,out)

def main():
    from schedule_v4 import assignments
    ap=argparse.ArgumentParser();ap.add_argument("--workers",type=int,default=24);args=ap.parse_args()
    if Path(sys.executable).parent.parent.name!="genshin":raise ValueError("Use scripts/network_python (genshin)")
    specs=assignments()
    ids=[s[0] for s in specs]
    if len(ids)!=433 or set(ids)!=set(scene_ids("development")):raise ValueError("Expected exactly 433 development installations")
    rows=sum(inventory()[i]["rows"] for i in ids)
    if digest(MODEL/"best.pt")!=EXPECTED or json.loads((MODEL/"development_selection.json").read_bytes())["selected_model_sha256"]!=EXPECTED:raise ValueError("Model differs from preselected v4 checkpoint")
    protocol=dict(model_sha256=EXPECTED,selection=digest(MODEL/"development_selection.json"),
        release_code={p.name:digest(p) for p in sorted((MODEL/"code").glob("*.py"))},
        implementation={p.name:digest(p) for p in (Path(__file__),HERE/"schedule_v4.py",HERE/"finalize.py",V4/"budgets/world_budget.py",MODEL/"collect.py",V4/"data/world_data.py")},
        world_inventory=digest(V4/"data/world_manifest.jsonl"),physical_rows=rows,rows_per_budget=rows,
        support_budgets=list(BUDGETS),query_chunk=QUERY_CHUNK,split="development",
        signed_residual="pred_total minus [total_position_mean_mm,total_orientation_rotvec_deg] at each query",
        position_threshold="0.2 times arithmetic mean of Euclidean XYZ lengths across all original rows and six equal budgets",
        orientation_threshold="0.2 times arithmetic mean of Euclidean rotation-vector difference lengths in degrees across the same rows and budgets",
        per_source_error="source_max_abs = max over four absolute source errors, each axis separately",
        weighting="Aggregate each query equally; independent unit for partitioning is the installation. No adjustment or per-model weighting.",
        assignments=[dict(physical_id=i,profile=p,layout=l,seed=s) for i,p,l,s in specs])
    here=HERE/"protocol.json"
    if here.exists():
        if json.loads(here.read_bytes())!=protocol:raise ValueError("Registered protocol differs")
    else:write_dict(here,protocol)
    (HERE/"scenes").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as workers:list(workers.map(run_scene,specs))
    print("Captured",len(specs),"development installations",rows,"observations per budget",flush=True)

if __name__=="__main__":main()
