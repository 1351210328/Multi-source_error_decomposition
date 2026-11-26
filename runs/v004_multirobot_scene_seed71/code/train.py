"""Virtual training and development only. Each run freezes its code and physical split."""
import argparse
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from episodes import ROOT, PROFILES, WEIGHTS, Episodes, inventory, sha, ADAPTER_PATH
from episodes import balanced_installations
from model import SceneModel

SOURCES = ("installation", "joint", "payload", "unknown")
HERE = Path(__file__).resolve().parent

def write_json(path,obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")

def components(task, pred):
    rows = task["targets"]["query"]
    ref = pred["total"]
    parts = ref.new_tensor([[r["contributions"][k]["position_mean_mm"]+r["contributions"][k]["orientation_rotvec_deg"] for k in SOURCES] for r in rows])
    total = ref.new_tensor([r["total_position_mean_mm"]+r["total_orientation_rotvec_deg"] for r in rows])
    return pred["parts"]-parts, pred["total"]-total

def masked_completion(task, pred):
    nominal = task["inputs"]["scene"]["robot_nominal"]
    radius = nominal["reach_reference_mm"]
    rating = nominal["rated_payload_kg"]
    factor = {"installation_translation_mm":1., "joint_offset_deg":radius*math.pi/180,
              "joint_compliance_rad_per_nm":radius*(radius/1000)*rating*9.81,
              "mass_kg":1/max(rating*.5,1e-6), "com_flange_mm":.02}
    target = task["targets"]["completion"]
    estimate = pred["completion"]
    pairs = [(target["scene"], estimate["scene"])]
    pairs.extend((t,estimate["load_groups"][g]) for g,t in target["load_groups"].items())
    terms = []
    for expected,predicted in pairs:
        for key, entry in expected.items():
            value = predicted[key]["estimate"].reshape(-1)
            truth = value.new_tensor(entry["value"]).reshape(-1)
            mask = value.new_tensor(entry["loss_mask"]).bool().expand_as(value)
            if not mask.any(): continue
            if key=="installation_rotation_wxyz":
                # Projective quaternion chord, first-order equal to angle in radians.
                chord = torch.minimum((value-truth).norm(),(value+truth).norm())
                delta = (2*radius*chord).reshape(1)
            else:
                delta = (value-truth)[mask]*factor[key]
            terms.append(F.smooth_l1_loss(delta, torch.zeros_like(delta)))
    return torch.stack(terms).mean() if terms else pred["total"].sum()*0

def objective(task,pred):
    part, total = components(task,pred)
    radius = task["inputs"]["scene"]["robot_nominal"]["reach_reference_mm"]
    scale = total.new_tensor([1.]*3+[radius*math.pi/180]*3)
    def loss(v):
        scaled=v*scale
        return F.smooth_l1_loss(scaled, torch.zeros_like(scaled))
    return loss(total)+2*loss(part)+.1*masked_completion(task,pred)

@torch.no_grad()
def validate(net, data, cfg):
    net.eval()
    per_task = []
    for name in sorted(data.entries):
        for ep in range(cfg.val_episodes):
            for profile in PROFILES:
                task=data.task(name,82413,16,12,ep,profile)
                out=net(task["inputs"])
                parts,tot=components(task,out)
                per_task.append(dict(scene=name, profile=profile, episode=ep,
                    pos_mae=tot[:,:3].abs().mean().item(), rot_mae=tot[:,3:].abs().mean().item(),
                    part_position_rmse=parts[:,:,:3].square().sum(-1).mean(0).sqrt().tolist(),
                    part_angle_rmse=parts[:,:,3:].square().sum(-1).mean(0).sqrt().tolist(),
                    completion=masked_completion(task,out).item(), objective=objective(task,out).item()))
    if not per_task: raise ValueError("Empty development pool")
    return per_task

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scene-block", type=int, default=12, help="Consecutive independently masked episodes per sampled fixed installation")
    p.add_argument("--run",required=True)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--validate-every",type=int,default=100)
    p.add_argument("--val-episodes",type=int,default=2)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--device",default="cpu")
    p.add_argument("--resume",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    rng=random.Random(args.seed)
    torch.manual_seed(args.seed)
    run=ROOT/"runs"/args.run
    run.mkdir(exist_ok=False)
    snap=run/"code"; snap.mkdir()
    for path in HERE.glob("*.py"): shutil.copy2(path,snap/path.name)
    shutil.copy2(ADAPTER_PATH,snap/"adapter_snapshot.py")
    write_json(run/"provenance.json",dict(arguments={k:str(v) for k,v in vars(args).items()},torch=str(torch.__version__),python=platform.python_version(),host=platform.node(),code_sha256={p.name:sha(p) for p in snap.glob("*.py")},parent_checkpoint_sha256=sha(args.resume) if args.resume else None))
    nominal_dir = ROOT / "production" / "nominal_native"
    write_json(run/"nominal_kinematics_sha256.json", {p.name:sha(p) for p in sorted(nominal_dir.glob("*.json"))})
    write_json(run/"runtime.json", dict(python=sys.executable, torch=str(torch.__version__), torch_path=torch.__file__, cuda_build=torch.version.cuda))
    manifest=inventory()
    write_json(run/"physical_splits.json",manifest)
    train=Episodes(manifest,"train");dev=Episodes(manifest,"development")
    net=SceneModel().to(args.device)
    if args.resume: net.load_state_dict(torch.load(args.resume,map_location=args.device,weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-5)
    best=float("inf");start=time.monotonic()
    with (run/"events.jsonl").open("x",buffering=1) as log:
        def event(**kw):
            print(json.dumps(dict(elapsed_s=round(time.monotonic()-start,3),**kw),allow_nan=False),file=log)
        scene_iterator = iter(())
        for step in range(args.steps+1):
            if step:
                net.train()
                if (step-1) % args.scene_block == 0:
                    name = next(scene_iterator, None)
                    if name is None:
                        scene_iterator = balanced_installations(train.entries, rng)
                        name = next(scene_iterator)
                profile=rng.choices(PROFILES,weights=WEIGHTS)[0]
                budget=rng.choice((8,16,32,64))
                task=train.task(name,args.seed,budget,16,step,profile)
                opt.zero_grad(set_to_none=True)
                loss=objective(task,net(task["inputs"]))
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
                event(step=step,kind="train",scene=name,profile=profile,budget=budget,loss=loss.item(),grad_norm=float(norm))
            if step%args.validate_every==0 or step==args.steps:
                vals=validate(net,dev,args)
                score=sum(v["objective"] for v in vals)/len(vals)
                event(step=step,kind="development",score=score,metrics=vals)
                if score<best:
                    best=score
                    torch.save(net.state_dict(),run/"best.tmp")
                    os.replace(run/"best.tmp",run/"best.pt")
                    write_json(run/"selected.json",dict(step=step,development_objective=score))
                print("step",step,"development",score,flush=True)
        torch.save(net.state_dict(),run/"last.pt")
        write_json(run/"finished.json",dict(steps=args.steps,best_development_objective=best))
if __name__=="__main__": main()
