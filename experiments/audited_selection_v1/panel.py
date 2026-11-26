"""One matched virtual development panel for source, total and completion model selection."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
for path in (ROOT,ROOT/"production",ROOT/"experiments"/"v001"):sys.path.insert(0,str(path))
from audit.training_partitions import verify_completed
from cohort import stratified
from fast_scene import load_scene
from losses import objective
from virtual_metrics import score

COHORT=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
DESIGNS=[("full",16,16),("full",64,32),("position_only",16,16),("position_only",64,64),
         ("position_only",64,32),("load_hidden",64,32),("mixed",16,16),("mixed",64,32),
         ("scene_hidden",64,64),("orientation_hidden",64,64)]
SEEDS=[17,29,41,53,67]


def digest(path):return sha256(path.read_bytes()).hexdigest()


def save(path,value):
    tmp=path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    os.replace(tmp,path)


def register():
    inventory=json.loads(COHORT.read_bytes())
    ids=stratified(inventory["entries"],"development",24,231119)
    spec=dict(ids=ids,seeds=SEEDS,frames=["scene","actual_base"],designs=DESIGNS,queries=20,
              cohort=str(COHORT),cohort_sha256=digest(COHORT),governance="development only",
              aggregation="mean across repeated seeds and design cells, then installation, then equal weight to each model",
              primary="training joint objective with part coefficient 2 and masked completion coefficient 0.1",
              source=digest(Path(__file__)))
    path=HERE/"design.json"
    with path.open("x") as stream:json.dump(spec,stream,indent=2)


def evaluate(name):
    design=json.loads((HERE/"design.json").read_bytes())
    if digest(COHORT)!=design["cohort_sha256"] or digest(Path(__file__))!=design["source"]:raise ValueError("Changed protocol")
    run=ROOT/"runs"/name
    proof=verify_completed(run)
    out=HERE/"results"/name;out.mkdir(parents=True,exist_ok=True)
    register=out/"receipt.json"
    bundle={"audit":proof,"design_sha256":digest(HERE/"design.json"),"scoring":{p.name:digest(p) for p in
            (ROOT/"experiments"/"v001"/"losses.py",ROOT/"experiments"/"v001"/"virtual_metrics.py",ROOT/"production"/"fast_scene.py",ROOT/"production"/"task_frame_adapter.py")}}
    if register.exists():
        if json.loads(register.read_bytes())!=bundle:raise ValueError("Existing receipt differs")
    else:save(register,bundle)
    inventory=json.loads(COHORT.read_bytes())["entries"]
    train_entries=json.loads((run/"physical_splits.json").read_bytes())["entries"]
    train_parents={r["parent_fixed_scene_id"] for r in train_entries.values() if r["split"]=="train"}
    if any(inventory[n]["parent_fixed_scene_id"] in train_parents for n in design["ids"]):raise ValueError("Cross-cohort leakage")
    sys.path.insert(0,str(run/"code"))
    from model import SceneModel
    checkpoint=torch.load(run/"best.pt",map_location="cpu",weights_only=True)
    net=SceneModel(**checkpoint["model_kwargs"]).eval();net.load_state_dict(checkpoint["state_dict"])
    by_model=defaultdict(list)
    with torch.inference_mode():
        for sid in design["ids"]:
            path=out/(sid+".json")
            if not path.exists():
                rows=[]
                for frame in design["frames"]:
                    scene=load_scene(sid,frame,root=ROOT/"production"/"strict_v1")
                    for profile,n,poses in design["designs"]:
                        for seed in design["seeds"]:
                            t=scene.sample_task(n_support=n,n_query=design["queries"],seed=seed,episode=0,profile=profile,
                                                missing_rate=.5,support_poses=poses)
                            pred=net(t["inputs"]);metrics=score(t,pred)
                            record_map=t["metadata"]["records"]
                            indices={k:[r["source_row_0based"] for r in records] for k,records in record_map.items()}
                            rows.append({"frame":frame,"profile":profile,"records":n,"poses":poses,"seed":seed,"indices_sha256":
                              sha256(json.dumps(indices,sort_keys=True).encode()).hexdigest(),
                              "joint_objective":float(objective(t,pred,2.,.1)), "metrics":metrics})
                save(path,rows)
            rows=json.loads(path.read_bytes())
            if len(rows)!=len(design["seeds"])*len(design["frames"])*len(design["designs"]):raise ValueError("Incomplete scene")
            by_model[inventory[sid]["model"]].append(float(np.mean([r["joint_objective"] for r in rows])))
    save(out/"finished.json",{"model_macro_joint_objective":float(np.mean([np.mean(v) for v in by_model.values()])),
          "models":len(by_model),"installations":len(design["ids"]),"cases":len(design["ids"])*len(rows),
          "by_model":{k:float(np.mean(v)) for k,v in by_model.items()},"run":name})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    g=a.add_mutually_exclusive_group(required=True);g.add_argument("--register",action="store_true");g.add_argument("--run")
    args=a.parse_args();torch.set_num_threads(1)
    if args.register:register()
    else:evaluate(args.run)
