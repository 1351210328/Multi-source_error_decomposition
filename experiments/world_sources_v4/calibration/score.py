"""Frozen descriptive positional absolute-error calibration in world axes."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import episodes, open_world, scene_ids, BUDGETS,LAYOUTS
from inference.predict import load_model_class

MODEL=STAGE/"model"
EXPECTED="2542e64361c7e7642ca4036b9669e329fc5c6388acd2844a83a1e2eb072ebcb5"
PROFILES=("full","mixed","position_only")
AXES=("X","Y","Z")
SOURCES=("installation","joint","payload","unknown")
SEED=420619
LIMIT=.2

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def fp(s):
    return hashlib.sha256(("world-fixed-calibration-v1/"+s).encode()).hexdigest()

def atomic(p,v):
    t=p.with_name(p.name+".tmp."+str(os.getpid()))
    t.write_text(json.dumps(v,allow_nan=False,indent=2));os.replace(t,p)

def init():
    torch.set_num_threads(1)
    global net
    ckpt=MODEL/"best.pt"
    if digest(ckpt)!=EXPECTED:raise ValueError("Different model release")
    pack=torch.load(ckpt,weights_only=True,map_location="cpu")
    net=load_model_class(MODEL/"code")(**pack["model_kwargs"]);net.load_state_dict(pack["state_dict"]);net.eval()

def mask_counts(field):
    m=np.atleast_1d(field["observed_mask"]).astype(np.int64)
    return [int(m.sum()),len(m)]

def run(spec):
    sid,n,layout,profile=spec
    dst=HERE/"scenes"/(sid+".npz")
    if dst.exists():return
    sc=open_world(sid,"calibration")
    errors=np.full((sc.n_rows,4,3),np.nan)
    seen=np.zeros(sc.n_rows,dtype=np.uint8)
    masks=[];max_gap=0.
    with torch.inference_mode():
        for ep in episodes(sc,n,SEED,profile,layout):
            public=ep.context()["inputs"]
            cache=net.condition(public)
            meta={k:mask_counts(field) for k,field in public["scene"].items() if isinstance(field,dict) and "observed_mask" in field}
            for k in ("mass_kg","com_flange_mm"):
                meta[k]=np.sum([mask_counts(g[k]) for g in public["load_groups"].values()],axis=0).tolist()
            meta["support_actual_orientation"]=np.sum([mask_counts(s["actual_orientation_wxyz"]) for s in public["support"]],axis=0).tolist()
            if profile=="position_only" and (any(v[0] for v in meta.values()) or any(s["actual_orientation_wxyz"]["value"] is not None for s in public["support"])):
                raise ValueError("Hidden values became visible")
            masks.append(meta)
            for start in range(0,len(ep.query_rows),512):
                ids=ep.query_rows[start:start+512]
                pub,truth,_=ep.numeric(ids)
                q=[dict(command_joint_deg=j.tolist(),target_pose=dict(position_mm=p.tolist(),orientation_wxyz=r.tolist()),load_group=g)
                   for j,p,r,g in zip(pub["command_joint_deg"],pub["target_position_mm"],pub["target_orientation_wxyz"],pub["load_group"])]
                pred=net(dict(public,query=q),support_cache=cache)
                parts=pred["parts"][:,:,:3].double().numpy()
                total=pred["total"][:,:3].double().numpy()
                gap=np.max(np.abs(parts.sum(1)-total))
                if gap>5e-5:raise ValueError("Additive output mismatch")
                if np.any(seen[ids]):raise ValueError("Row repeated")
                errors[ids]=np.abs(parts-truth["source_position_mean_mm"])
                seen[ids]=1;max_gap=max(max_gap,float(gap))
    if not np.isfinite(errors).all() or not (seen==1).all():raise ValueError("Incomplete or invalid residuals")
    tmp=dst.with_name(sid+".tmp.npz")
    np.savez_compressed(tmp,errors=errors,model=sc.model,masks=json.dumps(masks),max_gap=max_gap)
    os.replace(tmp,dst)

def make_plan():
    ids=sorted(scene_ids("calibration"),key=fp)
    if len(ids)!=427:raise ValueError("Calibration inventory changed")
    cells=sorted(itertools.product(BUDGETS,LAYOUTS,PROFILES),key=lambda c:fp(str(c)))
    specs=[(sid,*cells[i%len(cells)]) for i,sid in enumerate(ids)]
    selection=MODEL/"development_selection.json"
    if json.loads(selection.read_bytes())["selected_model_sha256"]!=EXPECTED:raise ValueError("Incoming checkpoint differs from development decision")
    d=dict(model=EXPECTED,selection=digest(selection),implementation=digest(Path(__file__)),sampler=digest(STAGE/"budgets/world_budget.py"),
          manifest=digest(STAGE/"data/world_manifest.jsonl"),data_api=digest(STAGE/"data/world_data.py"),
          release_code={p.name:digest(p) for p in sorted((MODEL/"code").glob("*.py"))},
          seed=SEED,limit_mm=LIMIT,sources=SOURCES,axes=AXES,method="One deterministic assignment per installation, all physical query rows exactly once over disjoint complementary held pose groups. Empirical row-pooled absolute errors with linear-interpolated quantiles. No fitting or selection.",assignments=specs)
    protocol=HERE/"protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_bytes())!=json.loads(json.dumps(d)):raise ValueError("Registered design differs")
    else:atomic(protocol,d)
    return specs

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--workers",type=int,default=20);args=ap.parse_args()
    if Path(sys.executable).parent.parent.name!="genshin":raise ValueError("Use genshin")
    (HERE/"scenes").mkdir(exist_ok=True)
    specs=make_plan()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:list(pool.map(run,specs))
    print("All",len(specs),"calibration installations evaluated",flush=True)

if __name__=="__main__":main()

