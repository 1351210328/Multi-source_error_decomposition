"""Evaluate matched native counterfactual mechanisms at the same saved rows and masks."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from cohort import ROOT, PRODUCTION, digest, put
from virtual_metrics import score
sys.path.insert(0,str(PRODUCTION))
from fast_scene import load_scene
from task_frame_adapter import adapt_task


def paired_task(scene,parent,n,queries,seed,profile):
    # Reuse the parent identifier for the official sampler's random key *only*.
    # Physics, measurements, assets, completion truth and contribution labels come from this variant.
    cfg=dict(scene.raw[0],scene_id=parent)
    task=scene.official.make_task((cfg,*scene.raw[1:]),scene.groups,scene.split,seed,n,queries,0,profile,.5)
    task["metadata"]["scene_id"]=scene.scene
    task["metadata"]["task_id"]=scene.scene+task["metadata"]["task_id"][len(parent):]
    return adapt_task(task,scene.frame,root=scene.root)


def public_identities(t):
    return {side:[(tuple(r["command_joint_deg"]),r["load_group"],m["source_row_0based"])
                 for r,m in zip(t["inputs"][side],t["metadata"]["records"][side])]
            for side in ("support","query")}


def main(args):
    if args.output.exists():raise FileExistsError(args.output)
    if not (args.checkpoint.parent/"finished.json").is_file():raise ValueError("Expected completed training run")
    config={"checkpoint_sha256":digest(args.checkpoint),"registry_sha256":digest(args.registry),
            "frames":args.frames,"profiles":args.profiles,"seeds":args.seeds,"budgets":args.budgets,"query_count":args.queries,
            "script_sha256":digest(Path(__file__)),"metric_sha256":digest(Path(__file__).with_name("virtual_metrics.py"))}
    if "test" in args.registry.name and not args.register:
        if not args.freeze or config!=json.loads(args.freeze.read_bytes()):
            raise ValueError("Locked paired interventions require a matching preregistration")
    if args.register:
        put(args.output,config);return
    code=args.checkpoint.parent/"code";sys.path.insert(0,str(code))
    from model import SceneModel
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    net=SceneModel(**state.get("model_kwargs",{})).eval()
    net.load_state_dict(state.get("state_dict",state))
    run_ids=json.loads((args.checkpoint.parent/"consumed_pool.json").read_bytes())["train"]
    train_manifest=json.loads((args.checkpoint.parent/"physical_splits.json").read_bytes())["entries"]
    train_parents={train_manifest[k]["parent_fixed_scene_id"] for k in run_ids}
    rows=[json.loads(l) for l in args.registry.read_text().splitlines()]
    if not rows:raise ValueError("No complete native interventions")
    args.output.mkdir(parents=True)
    put(args.output/"config.json",config);put(args.output/"paired_registry.json",rows)
    count=0
    with (args.output/"results.jsonl").open("x",buffering=1) as out, torch.inference_mode():
        for reg in rows:
            parent=reg["paired_parent_id"]
            if reg["parent_fixed_scene_id"] in train_parents:raise ValueError("Fixed installation was used to train this model")
            if len(reg["interventions"])!=3:raise ValueError("Incomplete intervention panel")
            for frame in args.frames:
                org=load_scene(parent,frame,root=ROOT/reg["baseline_root"])
                variants={v["mechanism"]:load_scene(v["id"],frame,root=args.registry.parent) for v in reg["interventions"]}
                for n in args.budgets:
                    for seed in args.seeds:
                        for profile in args.profiles:
                            first=paired_task(org,parent,n,args.queries,seed,profile)
                            ref=public_identities(first);baseline=net(first["inputs"])
                            y0=np.array([q["total_position_mean_mm"] for q in first["targets"]["query"]]);p0=baseline["total"][:,:3].cpu().numpy()
                            for kind,var in variants.items():
                                t=paired_task(var,parent,n,args.queries,seed,profile)
                                if public_identities(t)!=ref:raise ValueError("Intervention altered commands, loads, or row matching")
                                y1=np.array([q["total_position_mean_mm"] for q in t["targets"]["query"]])
                                pred=net(t["inputs"]);p1=pred["total"][:,:3].cpu().numpy()
                                delta=y1-y0;residual=(p1-p0)-delta
                                row=dict(scene=var.scene,parent=parent,model=reg["model"],frame=frame,
                                    mechanism=kind,budget=n,seed=seed,profile=profile,
                                    matched_response_rms_mm=float(np.sqrt(np.square(delta).sum(1).mean())),
                                    matched_prediction_delta_rmse_mm=float(np.sqrt(np.square(residual).sum(1).mean())),
                                    metrics=score(t,pred))
                                out.write(json.dumps(row,allow_nan=False)+"\n");count+=1
    put(args.output/"finished.json",{"physical_parents":len(rows),"paired_evaluations":count})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--register",action="store_true");p.add_argument("--freeze",type=Path)
    p.add_argument("--profiles",nargs="+",default=["full","position_only"]);p.add_argument("--frames",nargs="+",default=["scene","actual_base"])
    p.add_argument("--budgets",nargs="+",type=int,default=[16,64]);p.add_argument("--seeds",nargs="+",type=int,default=[17,29,41,53,67]);p.add_argument("--queries",type=int,default=16)
    torch.set_num_threads(2);main(p.parse_args())
