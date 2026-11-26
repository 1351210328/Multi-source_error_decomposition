"""Score controlled native interventions against their own baseline using exactly paired public observations."""
import argparse
import json
import fcntl
import os
import tempfile
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from cohort import ROOT, PRODUCTION, digest, put
from virtual_metrics import score, vector_rmse
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(PRODUCTION))
from audit.training_partitions import verify_completed
from e2_paired import load_paired_tasks
from inference.observability import certify, ordered_inputs

SOURCES=("installation","joint","payload","unknown")
REGISTRIES = {k:(PRODUCTION/"e2_v1"/v).resolve() for k,v in
              (("development","development_paired.jsonl"),("test","test_locked_paired.jsonl"))}


def masks(value):
    if isinstance(value,dict):
        if "observed_mask" in value:
            return value["observed_mask"]
        return {k:masks(v) for k,v in value.items() if isinstance(v,(list,dict))}
    if isinstance(value,list):
        return [masks(v) for v in value if isinstance(v,(list,dict))]
    return None


def observables(task):
    rows=task["targets"]["query"]
    total=np.array([q["total_position_mean_mm"]+q["total_orientation_rotvec_deg"] for q in rows])
    parts=np.array([[q["contributions"][k]["position_mean_mm"]+q["contributions"][k]["orientation_rotvec_deg"]
                     for k in SOURCES] for q in rows])
    return total,parts


def relative_rotation_error(y0,y1,p0,p1):
    rot=lambda x: Rotation.from_rotvec(x[:,3:],degrees=True)
    delta=rot(y1)*rot(y0).inv()
    estimate=rot(p1)*rot(p0).inv()
    return float(np.sqrt(np.mean(np.rad2deg((estimate*delta.inv()).magnitude())**2)))


def main(a):
    partition=next((k for k,v in REGISTRIES.items() if v==a.registry.resolve()),None)
    if not partition:raise ValueError("Use one of the independently verified E2 paired registries")
    audit=verify_completed(a.checkpoint.parent)
    if audit["weights_sha256"].get(a.checkpoint.name)!=digest(a.checkpoint):raise ValueError("Unregistered weights")
    config={"checkpoint_sha256":digest(a.checkpoint),"registry_sha256":digest(a.registry),"training_audit":audit,
            "frames":a.frames,"profiles":a.profiles,"seeds":a.seeds,"budgets":a.budgets,"queries":a.queries,
            "partition":partition,"source":{p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name("virtual_metrics.py"),
               ROOT/"inference"/"observability.py",PRODUCTION/"e2_paired.py",PRODUCTION/"fast_scene.py",PRODUCTION/"task_frame_adapter.py"]}}
    if a.register:
        cert={"protocol":config,"output":str(a.output.resolve())}
        if a.output.exists():raise FileExistsError(a.output)
        with a.register.open("x") as f:json.dump(cert,f,indent=2)
        return
    if partition=="test":
        if not a.freeze:raise ValueError("Register the chosen E2 run before evaluating")
        if json.loads(a.freeze.read_bytes())!={"protocol":config,"output":str(a.output.resolve())}:raise ValueError("Changed E2 protocol")
    code=a.checkpoint.parent/"code";sys.path.insert(0,str(code))
    from model import SceneModel
    state=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    net=SceneModel(**state.get("model_kwargs",{})).eval()
    net.load_state_dict(state["state_dict"])
    manifest=json.loads((a.checkpoint.parent/"physical_splits.json").read_bytes())["entries"]
    train={v["parent_fixed_scene_id"] for v in manifest.values() if v["split"]=="train"}
    rows=[json.loads(line) for line in a.registry.read_text().splitlines()]
    if not rows:raise ValueError("No paired installations")
    if any(row["parent_fixed_scene_id"] in train or len(row["interventions"])!=3 for row in rows):
        raise ValueError("Unexpected installation overlap or incomplete interventions")
    destination=a.output
    destination.parent.mkdir(parents=True,exist_ok=True)
    lock=(destination.parent/("."+destination.name+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if destination.exists():
        done=json.loads((destination/"finished.json").read_bytes())
        if json.loads((destination/"config.json").read_bytes())!=config or digest(destination/"results.jsonl")!=done["results_sha256"]:
            raise RuntimeError("Existing E2 evaluation differs from registered computation")
        return
    a.output=Path(tempfile.mkdtemp(prefix="."+destination.name+".working.",dir=destination.parent))
    put(a.output/"config.json",config);put(a.output/"registry.json",rows)
    count=0
    with (a.output/"results.jsonl").open("x",buffering=1) as out,torch.inference_mode():
        for row in rows:
            for frame in a.frames:
                for n in a.budgets:
                    for seed in a.seeds:
                        for profile in a.profiles:
                            tasks=load_paired_tasks(row["paired_parent_id"],partition,frame=frame,n_support=n,n_query=a.queries,
                                                    seed=seed,profile=profile,production_root=PRODUCTION)
                            ref=tasks.pop("baseline");sig=masks(ref["inputs"])
                            truth0,parts0=observables(ref);out0=net(ordered_inputs(ref["inputs"]));pred0=out0["total"].numpy()
                            for mechanism,task in tasks.items():
                                if masks(task["inputs"])!=sig:raise ValueError("Public intervention masks differ")
                                truth1,parts1=observables(task);pred=net(ordered_inputs(task["inputs"]));pred1=pred["total"].numpy()
                                pred,_=certify(task["inputs"],pred,paired=hasattr(net,"paired_load"))
                                delta=truth1-truth0;error=(pred1-pred0)-delta
                                part_error=(pred["parts"]-out0["parts"]).numpy()-(parts1-parts0)
                                record=dict(parent=row["paired_parent_id"],mechanism=mechanism,model=row["model"],frame=frame,
                                    profile=profile,budget=n,seed=seed,matched_response_rms_mm=vector_rmse(delta[:,:3]),
                                    matched_prediction_delta_rmse_mm=vector_rmse(error[:,:3]),
                                    matched_rotation_effect_geodesic_rmse_deg=relative_rotation_error(truth0,truth1,pred0,pred1),
                                    source_effect_vector_rmse_mm={s:vector_rmse(part_error[:,i,:3]) for i,s in enumerate(SOURCES)},
                                    source_effect_rotvec_rmse_deg={s:vector_rmse(part_error[:,i,3:]) for i,s in enumerate(SOURCES)},
                                    metrics=score(task,pred))
                                out.write(json.dumps(record,allow_nan=False)+"\n");count+=1
    put(a.output/"finished.json",{"parents":len(rows),"matched_cases":count,"results_sha256":digest(a.output/"results.jsonl")})
    os.rename(a.output,destination)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint","registry","output"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--register",type=Path);p.add_argument("--freeze",type=Path)
    p.add_argument("--profiles",nargs="+",default=["full","position_only"]);p.add_argument("--frames",nargs="+",default=["scene","actual_base"])
    p.add_argument("--budgets",nargs="+",type=int,default=[16,64]);p.add_argument("--seeds",nargs="+",type=int,default=[17,29,41,53,67]);p.add_argument("--queries",type=int,default=16)
    torch.set_num_threads(2);main(p.parse_args())
