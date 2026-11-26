"""Development-only controlled joint feedback interventions on frozen network inputs."""
from collections import defaultdict
from copy import deepcopy
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from cohort import stratified
from fast_scene import load_scene
from inference.runtime_validation import apply_public_validation

RUNS=("strict_growth_1200_v009_s17","strict_growth_1200_v011_s17","strict_growth_1200_v012_s41")
NAMES=("total","installation","joint","payload","unknown")
STEPS=(.03125,-.0625,.125,-.03125,.0625,-.125)
FULL=(1,)*6
PART=(1,0,1,0,1,0)
NONE=(0,)*6
CONDITIONS={"missing":(NONE,0),"full_known_zero":(FULL,0),"partial_known_zero":(PART,0),
            "partial_positive":(PART,1),"full_positive":(FULL,1),"full_negative":(FULL,-1)}
PAIRS=[("missing",c) for c in CONDITIONS if c!="missing"]+[
       ("full_known_zero","full_positive"),("full_known_zero","full_negative"),
       ("partial_known_zero","partial_positive")]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def module(name,file):
    obj=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(obj);obj.loader.exec_module(mod)
    return mod

def old_real_tasks():
    # Open only files that contain an explicitly permitted support or development row;
    # extract y for observed support only, and stop at the final allowed row of each file.
    rd=module("joint_feedback_real_projection",ROOT/"evaluation/v003/real_data.py")
    manifest=rd.frozen_manifest()
    tasks={}
    for robot,meta in manifest.items():
        split=meta["partitions"]
        support=meta["support_order"]["17"][:16]; query=split["development"][:8]
        assert set(support)<=set(split["pool"]) and set(query)<=set(split["development"])
        assert not (set(support+query)&(set(split["test"])|set(split.get("calibration",[]))))
        requested=defaultdict(dict)
        for key in support+query:
            filename,rownum=key.rsplit("#",1)
            requested[filename][int(rownum)]=key
        records={}
        for rel,line_ids in requested.items():
            for enc in ("utf-8-sig","gb18030"):
                try:
                    with (rd.v1.RAW/rel).open(encoding=enc,newline="") as f:
                        for i,row in enumerate(csv.DictReader(f),2):
                            if i>max(line_ids): break
                            if i not in line_ids: continue
                            key=line_ids[i];qcols=list("123456") if "1" in row else [f"a{k}" for k in range(1,7)]
                            q=np.array([float(row[k]) for k in qcols])
                            p=np.array([float(row[k]) for k in "xyz"])
                            rvec=np.array([float(row["TPC_R"+k]) for k in "xyz"]) if robot=="UR5" else None
                            records[key]={"q":q,"p":p,"rotvec":rvec}
                            if key in support:
                                records[key]["y"]=np.array([float(row[k+"-real"]) for k in "xyz"])-p
                    break
                except UnicodeDecodeError:
                    if enc=="gb18030": raise
        assert len(records)==len(support+query) and all("y" not in records[k] for k in query)
        tasks["real_development|"+robot]=rd.task_input(robot,support,query,records)
    return tasks

def tasks():
    sample=ROOT/"inference/checks/public_position_only.json"
    public={"public_example|position_only":json.loads(sample.read_bytes())}
    cohort_path=ROOT/"experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json"
    reg=json.loads(cohort_path.read_bytes())
    selected=stratified(reg["entries"],"development",4,6551)
    for sid in selected:
        for frame in ("scene","actual_base"):
            scene=load_scene(sid,frame,root=Path(reg["physical_root"]))
            for profile in ("position_only","mixed"):
                value=scene.sample_task(n_support=16,n_query=8,seed=29,profile=profile,support_poses=16)["inputs"]
                public[f"virtual_development|{sid}|{frame}|{profile}"]=value
    public.update(old_real_tasks())
    return public,selected,digest(sample),digest(cohort_path)

def change(public,mask,scale):
    pub=deepcopy(public)
    values=np.asarray(STEPS)*scale
    for row in pub["support"]:
        q=row["command_joint_deg"]
        val=[q[i]+values[i] if mask[i] else None for i in range(6)]
        if not any(mask):
            field={"observed_mask":0,"value":None}
        elif all(mask):
            field={"observed_mask":1,"value":val}
        else:
            field={"observed_mask":list(mask),"value":val}
        row["joint_feedback_deg"]=field
    return pub

def signatures(public):
    return sorted(json.dumps((r["command_joint_deg"],r["joint_feedback_deg"]),sort_keys=True) for r in public["support"])

def compare(a,b):
    diff=b.double()-a.double()
    return np.stack([diff[:,:,:3].norm(dim=-1).numpy(),diff[:,:,3:].norm(dim=-1).numpy()],axis=-1)

def main():
    torch.set_num_threads(1)
    public,selected,sample_hash,cohort_hash=tasks()
    sides={k:("real" if k.startswith("real") else "virtual") for k in public}
    assert all(r["joint_feedback_deg"]=={"observed_mask":0,"value":None} for p in public.values() for r in p["support"])
    details={}; weights={}; paths={}; shape={}
    with tempfile.TemporaryDirectory(dir=HERE) as scratch,torch.inference_mode():
        # Use the actual current release validation for canonical optional scalar forms.
        folder=Path(scratch);pfile=folder/"predict.py";shutil.copy2(ROOT/"inference/predict.py",pfile)
        shutil.copy2(ROOT/"inference/observability.py",folder/"observability.py");apply_public_validation(pfile)
        sys.path.insert(0,str(folder))
        try: predictor=module("feedback_public_prepare",pfile)
        finally: sys.path.pop(0)
        for run in RUNS:
            run_dir=ROOT/"runs"/run
            model=predictor.FrozenScenePredictor(run_dir/"best.pt").model
            physical=run_dir/"code/physical_model.py"; adapter=run_dir/"code/adapter_snapshot.py"
            sources=physical.read_text().splitlines()
            path_keys=("field(r.get('joint_feedback_deg'","fb.append(torch.cat(","obs=self.obs(torch.cat(",
                       "h=obs.mean(0)","rho=self.hyper(torch.cat(","g=self.group(torch.cat(","mean=self.unknown(")
            paths[run]={"physical_model_sha256":digest(physical),"adapter_sha256":digest(adapter),
                        "weight_sha256":digest(run_dir/"best.pt"),
                        "lines":{needle:[i for i,s in enumerate(sources,1) if needle in s] for needle in path_keys},
                        "adapter_encoder_warning":"always absent: source q_actual is not an encoder measurement" in adapter.read_text()}
            weights[run]={"value_columns_l2":model.obs[0].weight[:,-21:-15].norm(dim=0).tolist(),
                          "mask_columns_l2":model.obs[0].weight[:,-15:-9].norm(dim=0).tolist()}
            out_run={}
            for key,example in public.items():
                outs={}
                for name,(mask,sign) in CONDITIONS.items():
                    sent=change(example,mask,sign)
                    inputs=predictor.prepare(sent)
                    assert signatures(sent)==signatures(inputs)
                    capture=[]
                    def tap(layer,args):
                        if len(capture)==0: capture.append(args[0][:,-21:-9].detach().cpu())
                    handler=model.obs[0].register_forward_pre_hook(tap)
                    try: pred=model(inputs)
                    finally:handler.remove()
                    assert len(capture)==1 and len(capture[0])==len(inputs["support"])
                    exp=capture[0].new_tensor([x*m*sign for x,m in zip(STEPS,mask)]+list(mask))
                    residual=(capture[0]-exp).abs().max().item()
                    assert residual<0.0000611,(key,name,residual)
                    outs[name]=torch.cat((pred["total"][:,None,:],pred["parts"]),1).detach().cpu()
                    assert torch.isfinite(outs[name]).all() and torch.allclose(
                        pred["total"],pred["parts"].sum(1),rtol=1e-6,atol=5e-5)
                    assert "joint_feedback_deg" not in pred["completion"]["scene"]
                shape[key]={"support":len(example["support"]),"query":len(example["query"])}
                out_run[key]={}
                for lower,higher in PAIRS:
                    delta=compare(outs[lower],outs[higher])
                    out_run[key][higher+"_vs_"+lower]={"mean_query_l2":delta.mean(0).tolist(),
                                                        "maximum_query_l2":delta.max(0).tolist()}
            details[run]=out_run
    summary={}
    for run,values in details.items():
        summary[run]={}
        for domain in ("real","virtual"):
            subset=[r for key,r in values.items() if sides[key]==domain]
            summary[run][domain]={}
            for lower,higher in PAIRS:
                k=higher+"_vs_"+lower
                summary[run][domain][k]={
                    "mean_across_tasks_query_mean":np.mean([r[k]["mean_query_l2"] for r in subset],0).tolist(),
                    "largest_query_l2":np.max([r[k]["maximum_query_l2"] for r in subset],0).tolist()}
    report={"scope":"Uncalibrated artificial support feedback readings on public, synthetic-development and old real development command/query inputs. No query labels read for real tasks.",
            "runs":list(RUNS),"axes":list(NAMES),"units":["mm Euclidean vector change","degree Euclidean change of predicted rotation vector in the same output frame"],
            "step_deg":STEPS,"partial_mask":PART,"comparisons":PAIRS,"tasks":shape,"development_scenes":selected,
            "input_sha256":sample_hash,"cohort_sha256":cohort_hash,"physics_paths":paths,"first_layer_columns":weights,
            "genshin":sys.executable,"torch":str(torch.__version__),"script_sha256":digest(Path(__file__)),
            "checks":"All outputs finite and four contributions close; provided values and missing axes preserved through prepare; [delta*mask,mask] in first observation layer checked every forward; raw feedback is not a completion output.",
            "summary":summary,"per_task":details}
    (HERE/"development.json").write_text(json.dumps(report,indent=1,ensure_ascii=False,allow_nan=False)+"\n")
    print("Tasks",len(public),"comparisons",len(PAIRS),"forward passes",len(public)*len(RUNS)*len(CONDITIONS))
    for k,by in summary.items():
        print(k,{domain:[[round(t,6) for t in rows[n]["mean_across_tasks_query_mean"][0]] for n in
                     ("full_known_zero_vs_missing","partial_known_zero_vs_missing","full_positive_vs_full_known_zero")]
                 for domain,rows in by.items()})

if __name__=="__main__":main()

