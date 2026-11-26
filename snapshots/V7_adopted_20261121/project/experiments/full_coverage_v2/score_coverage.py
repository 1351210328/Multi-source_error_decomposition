"""Evaluate complete disjoint installation partitions and retain actual row acknowledgements."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
from hashlib import sha256
import fcntl
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from common import ROOT,STAGE,COHORT,data_api,digest,model_class,read,schedule,seed_of,write

def build_shared():
    path=STAGE/"scoring_snapshot"
    path.mkdir(exist_ok=True)
    with (path/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rec=path/"hashes.json"
        if not rec.exists():
            dest=path/"protocol/data";dest.mkdir(parents=True,exist_ok=True)
            sources={dest/f.name:f for f in (STAGE/"data").glob("*.py")}
            for n in ("losses.py","virtual_metrics.py"):sources[dest.parent/n]=ROOT/"experiments/v001"/n
            for target,original in sources.items():shutil.copy2(original,target)
            write(rec,{str(p.relative_to(path)):digest(p) for p in sources})
        for n,h in read(rec).items():
            if digest(path/n)!=h:raise ValueError("Frozen scoring data adapter changed")
    return path


def evaluate_worker(rank,world,settings):
    out=Path(settings["output"]);shared=Path(settings["shared"])
    fc,Recorder=data_api(shared)
    from losses import objective
    from virtual_metrics import masked_completion
    from inference.observability import certify
    torch.set_num_threads(1)
    checkpoint=torch.load(settings["checkpoint"],weights_only=True,map_location="cpu")
    net=model_class(Path(settings["model_dir"]))(**checkpoint["model_kwargs"])
    net.load_state_dict(checkpoint["state_dict"]);net.eval()
    split=settings["split"];preset=settings["preset"]
    radii=settings["radii"];timestamp=time.monotonic()
    with torch.inference_mode(),Recorder(out/"coverage",f"rank_{rank}") as ledger:
        for i,sid in enumerate(settings["ids"][rank::world]):
            scorepath=out/"scenes"/(sid+".json")
            if scorepath.exists():continue
            frame,profile,budget,poses,seed=schedule(sid,0,83917,"evaluation")
            if preset.startswith("site_"):
                frame=preset.removeprefix("site_");profile="position_only";budget=64;poses=64
            scene=fc.open_scene(sid,frame,expected_split=split)
            episodes=scene.episodes(budget,seed,profile,support_poses=poses)
            seen=np.zeros(scene.n_rows,dtype=bool)
            total_ss=np.zeros(3); observed_ss=np.zeros(3); angle_ss=0.
            part_ss=np.zeros(4); rot_ss=np.zeros(4);signal_ss=np.zeros(4);signal_rot_ss=np.zeros(4)
            total_axis_abs=np.zeros(3);joint_sum=0.;closure=0.;observed_norms=[];geo_angles=[]
            status_sum=defaultdict(lambda:np.zeros(3));covered=np.zeros(2);signal0=0.;signal_angle=0.
            for ep in episodes:
                ctx=ep.context()
                cache=net.condition(ctx["inputs"])
                for index,task in enumerate(ep.iter_tasks(settings["chunk"])):
                    pred=net(task["inputs"],support_cache=cache)
                    ids=np.asarray([r["source_row_0based"] for r in task["metadata"]["records"]["query"]],dtype=np.int32)
                    if seen[ids].any():raise ValueError("Evaluated duplicate query")
                    y=ep.numeric(ids)[1]
                    total=pred["total"].double().numpy();parts=pred["parts"].double().numpy()
                    if total.shape!=(len(ids),6) or parts.shape!=(len(ids),4,6) or not np.isfinite(parts).all() or not np.isfinite(total).all():
                        raise ValueError("Invalid conditional source predictions")
                    pe=total[:,:3]-y["total_position_mean_mm"];single=total[:,:3]-y["total_position_observed_mm"]
                    single_norm=np.linalg.norm(single,axis=1)
                    angles=np.rad2deg((Rotation.from_rotvec(total[:,3:],degrees=True)*Rotation.from_rotvec(y["total_orientation_rotvec_deg"],degrees=True).inv()).magnitude())
                    part=parts[:,:,:3]-y["source_position_mean_mm"];rot=parts[:,:,3:]-y["source_orientation_rotvec_deg"]
                    total_ss+=np.square(pe).sum(0);observed_ss+=np.square(single).sum(0);angle_ss+=np.dot(angles,angles)
                    total_axis_abs+=np.abs(pe).sum(0)
                    part_ss+=np.square(part).sum((0,2));rot_ss+=np.square(rot).sum((0,2))
                    signal_ss+=np.square(y["source_position_mean_mm"]).sum((0,2));signal_rot_ss+=np.square(y["source_orientation_rotvec_deg"]).sum((0,2))
                    signal0+=np.square(y["total_position_mean_mm"]).sum();signal_angle+=np.square(y["total_orientation_rotvec_deg"]).sum()
                    closure=max(closure,float(np.abs(parts.sum(1)-total).max()))
                    if closure>5e-5:raise ValueError("Source closure failed")
                    joint_sum+=float(objective(task,pred,2.,.1))*len(ids)
                    if index==0:
                        public,_=certify(task["inputs"],pred,paired=hasattr(net,"paired_load"))
                        for k,v in masked_completion(task,public,True).items():
                            status_sum[k]+=np.array([v["count"],v["estimated"],v["squared_error_sum"]])
                    if split=="calibration":
                        observed_norms.append(single_norm.astype(np.float32));geo_angles.append(angles.astype(np.float32))
                    if radii:
                        covered+=np.array([np.sum(single_norm<=radii["position_observed_mm"]),np.sum(angles<=radii["orientation_deg"])])
                    ledger.record(ep,ids,f"{sid}.{ep.fold}.{index}")
                    seen[ids]=True
            n=scene.n_rows
            if not seen.all():raise ValueError("Evaluation did not consume an entire installation")
            result={"sid":sid,"model":scene.model,"rows":n,"frame":frame,"profile":profile,"budget":budget,"poses":poses,"source_sha256":scene.raw_sha256,
                    "joint_loss":joint_sum/n,"total_mm":math.sqrt(total_ss.sum()/n),"observed_mm":math.sqrt(observed_ss.sum()/n),
                    "axis_mae_mm":float(total_axis_abs.mean()/n),"total_deg":math.sqrt(angle_ss/n),
                    "total_signal_mm":math.sqrt(signal0/n),"total_signal_deg":math.sqrt(signal_angle/n),
                    "source_mm":np.sqrt(part_ss/n).tolist(),"source_deg":np.sqrt(rot_ss/n).tolist(),
                    "source_signal_mm":np.sqrt(signal_ss/n).tolist(),"source_signal_deg":np.sqrt(signal_rot_ss/n).tolist(),
                    "max_closure":closure,"public_completion_counts_estimates_sse":{k:v.tolist() for k,v in status_sum.items()}}
            if radii:result["single_row_coverage"]=(covered/n).tolist()
            if split=="calibration":
                archive=out/"calibration_norms";archive.mkdir(exist_ok=True)
                np.savez_compressed(archive/(sid+".npz"),pos=np.concatenate(observed_norms),rot=np.concatenate(geo_angles))
            write(scorepath,result)
            if (i+1)%50==0 and rank==0:print("worker0 installations",i+1,round(time.monotonic()-timestamp,1),flush=True)


def summarize(out,settings):
    fields=["joint_loss","total_mm","observed_mm","axis_mae_mm","total_deg","total_signal_mm","total_signal_deg",
            "source_mm","source_deg","source_signal_mm","source_signal_deg"]
    if settings["radii"]:fields.append("single_row_coverage")
    by_model=defaultdict(list);rows=0;max_closure=0.;hashes={}
    for sid in settings["ids"]:
        p=out/"scenes"/(sid+".json");r=read(p);assert r["sid"]==sid
        by_model[r["model"]].append(r);rows+=r["rows"];max_closure=max(max_closure,r["max_closure"]);hashes[sid]=digest(p)
    vals={m:{f:np.mean([r[f] for r in rs],axis=0).tolist() for f in fields} for m,rs in by_model.items()}
    macro={f:np.mean([r[f] for r in vals.values()],axis=0).tolist() for f in fields}
    summary={"rows":rows,"models":len(by_model),"installations":len(settings["ids"]),"max_source_closure":max_closure,
             "aggregation":"query records within physical installation, installations within model, equal models",
             "source_order":["installation","joint","payload","unknown"],"model_macro":macro,"by_model":vals,"scene_scores":hashes}
    if settings["split"]=="calibration":
        xs=[];ys=[]
        for sid in settings["ids"]:
            with np.load(out/"calibration_norms"/(sid+".npz"),allow_pickle=False) as ar:xs.append(ar["pos"]);ys.append(ar["rot"])
        x=np.concatenate(xs);y=np.concatenate(ys);assert len(x)==len(y)==rows
        summary["empirical_90pct_radii"]={"position_observed_mm":float(np.quantile(x,.90,method="higher")),
                                          "orientation_deg":float(np.quantile(y,.90,method="higher"))}
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True);p.add_argument("--checkpoint",required=True,type=Path);p.add_argument("--model-dir",required=True,type=Path)
    p.add_argument("--split",required=True,choices=("development","calibration","test"))
    p.add_argument("--preset",choices=("balanced","site_scene","site_actual_base"),default="balanced")
    p.add_argument("--workers",type=int,default=10);p.add_argument("--chunk",type=int,default=384);p.add_argument("--pilot",type=int,default=0)
    a=p.parse_args()
    if Path(sys.executable).parent.parent.name!="genshin" or Path(a.name).name!=a.name:raise ValueError("Invalid runtime/name")
    shared=build_shared()
    fc,_=data_api(shared);ids=sorted(fc.scene_ids(a.split));radii={}
    if a.pilot:
        if a.split!="development":raise ValueError("Only development rehearsals allowed")
        ids=ids[:a.pilot]
    if a.split!="development":
        decision=read(STAGE/"selected_real_retest.json")
        if not decision["confirm_retest"] or decision["candidate"]!=a.name or decision["weights_sha256"]!=digest(a.checkpoint):
            raise ValueError("Final virtual endpoints require the selected checkpoint")
        if a.split=="test":
            cal=STAGE/"virtual"/a.name/("calibration_"+a.preset)/"finished.json"
            radii=read(cal)["empirical_90pct_radii"]
    tag=a.split+"_"+a.preset+(f"_pilot{a.pilot}" if a.pilot else "")
    out=STAGE/"virtual"/a.name/tag;out.mkdir(parents=True,exist_ok=True)
    with (out/"operator.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec={"checkpoint":str(a.checkpoint.resolve()),"weights_sha256":digest(a.checkpoint),"model_dir":str(a.model_dir.resolve()),
              "model_files":{p.name:digest(p) for p in sorted(a.model_dir.glob("*.py"))},"name":a.name,"split":a.split,"preset":a.preset,"pilot":a.pilot,
              "ids":ids,"world":a.workers,"chunk":a.chunk,"shared":str(shared),"data_sha256":digest(shared/"hashes.json"),"radii":radii,
              "output":str(out),"scorer_sha256":digest(Path(__file__)),"schedule_sha256":digest(STAGE/"common.py")}
        if (out/"protocol.json").exists():
            if spec!=read(out/"protocol.json"):raise ValueError("Evaluation protocol changed")
        else:write(out/"protocol.json",spec)
        if (out/"finished.json").exists():return
        ctx=mp.get_context("fork");children=[]
        for rank in range(a.workers):
            child=ctx.Process(target=evaluate_worker,args=(rank,a.workers,spec));child.start();children.append(child)
        for c in children:c.join()
        if any(c.exitcode!=0 for c in children):raise RuntimeError("At least one evaluation shard failed")
        summary=summarize(out,spec);summary["protocol_sha256"]=digest(out/"protocol.json")
        summary["completed_utc"]=datetime.now(timezone.utc).isoformat()
        write(out/"finished.json",summary);print(a.name,tag,summary["rows"],summary["model_macro"],flush=True)

if __name__=="__main__":main()

