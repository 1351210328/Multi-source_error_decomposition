"""Paired tests on independent development installations for optional joint-feedback repeat evidence."""
import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from audit.training_partitions import verify_completed
from cohort import stratified
from fast_scene import load_scene
from inference.export_selected import local_dependencies
from inference.predict import load_model_class, json_value
from inference.observability import certify, ordered_inputs
from inference.runtime_schema import apply_acquisition_contract
from inference.runtime_feedback import apply_feedback_contract
from virtual_metrics import score


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def observed(v):
    return {"value":v,"observed_mask":int(v is not None)}


def identical(a,b):
    for name in ("total","parts"):
        if not torch.equal(a[name].contiguous().view(torch.uint8),b[name].contiguous().view(torch.uint8)):
            raise AssertionError(f"{name} changed at the byte level")
    if json_value(a["completion"])!=json_value(b["completion"]):raise AssertionError("Completion differs")


def forward(net,public,diagnose=False):
    public=ordered_inputs(public)
    result=net(public,return_diagnostics=True) if diagnose else net(public)
    return certify(public,result,paired=hasattr(net,"paired_load"))[0]


def mixed_repeats(task,seed):
    rng=np.random.default_rng(seed)
    result=deepcopy(task);rows=[]
    for term in result["inputs"]["support"]:
        angles=np.array(term["command_joint_deg"],float)
        xyz=np.array(term["total_position_error_mm"],float)
        for i,(offset,sigma) in enumerate(((0.,.02),(0.,.02),(0.,.02),(0.,.02),(.25,1.),(-.25,1.),(.25,1.),(-.25,1.))):
            row=deepcopy(term);position=angles.copy();position[0]+=offset
            row["joint_feedback_deg"]={"observed_mask":[1,0,0,0,0,0],"value":[float(position[0]),None,None,None,None,None]}
            row["total_position_error_mm"]=(xyz+rng.normal(0.,sigma,3)).tolist()
            row["measurement_precision_mm"]=observed(None)
            row["measurement_method"]=observed("synthetic_gaussian_observation")
            row["data_quality"]=observed(None);row["batch_token"]=observed(None);row["repeat_index"]=observed(i+1)
            rows.append(row)
    result["inputs"]["support"]=rows
    pooled=deepcopy(result)
    for row in pooled["inputs"]["support"]:row["joint_feedback_deg"]=observed(None)
    return result,pooled


def run(name,stress):
    if Path(sys.executable).parent.parent.name!="genshin":raise RuntimeError("Use genshin")
    torch.set_num_threads(1)
    training=ROOT/"runs"/name;receipt=verify_completed(training)
    dest=HERE/(name+("_stress" if stress else "_identity")+".json")
    if dest.exists():raise FileExistsError(dest)
    manifest=ROOT/"experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json"
    catalog=json.loads(manifest.read_bytes());ids=stratified(catalog["entries"],"development",8,6551)
    cases=[];results=[]
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as scratch,torch.inference_mode():
        source=Path(scratch)/"code";source.mkdir()
        for p in local_dependencies(training/"code"):shutil.copy2(p,source/p.name)
        acquisition=apply_acquisition_contract(source);extension=apply_feedback_contract(source)
        bundle=torch.load(training/"best.pt",weights_only=True)
        old,new=[load_model_class(p)(**bundle["model_kwargs"]).eval() for p in (training/"code",source)]
        for net in (old,new):net.load_state_dict(bundle["state_dict"])
        for idx,sid in enumerate(ids):
            for frame in ("scene","actual_base"):
                scene=load_scene(sid,frame,root=Path(catalog["physical_root"]))
                for profile in ("full","mixed","load_hidden","scene_hidden","orientation_hidden","position_only"):
                    original=scene.sample_task(n_support=16,n_query=12,seed=41,profile=profile,support_poses=16)
                    public=original["inputs"]
                    ref=forward(old,public)
                    out=forward(new,public)
                    identical(ref,out)
                    fixed=deepcopy(public)
                    for row in fixed["support"]:
                        row["joint_feedback_deg"]=observed(list(row["command_joint_deg"]))
                    identical(ref,forward(new,fixed))
                    cases.append([sid,frame,profile])
                    if not stress or profile not in ("full","position_only"):continue
                    t=scene.sample_task(n_support=8,n_query=12,seed=41,profile=profile,support_poses=8)
                    for seed in (17,41,67):
                        eg,pool=mixed_repeats(t,np.random.SeedSequence([idx,seed]))
                        active=forward(new,eg["inputs"],True)
                        missing=forward(new,pool["inputs"],True)
                        diag=active["diagnostics"]["acquisition_evidence"]["feedback"]
                        neutral=missing["diagnostics"]["acquisition_evidence"]["feedback"]
                        if neutral["active"]:raise AssertionError("No-feedback baseline active")
                        a,b=score(eg,active),score(pool,missing)
                        row={"sid":sid,"frame":frame,"profile":profile,"seed":seed,"active":bool(diag["active"]),"total_with_feedback":a["position_vector_rmse_mm"],"total_hidden":b["position_vector_rmse_mm"]}
                        for key in ("installation","joint","payload","unknown"):
                            row[key+"_with_feedback"]=a["sources"][key]["error_position_rmse_mm"]
                            row[key+"_hidden"]=b["sources"][key]["error_position_rmse_mm"]
                        results.append(row)
    summary={}
    for f in ("scene","actual_base"):
        for mode in ("full","position_only"):
            subset=[r for r in results if r["frame"]==f and r["profile"]==mode]
            if subset:
                summary[f+"|"+mode]={k:float(np.mean([r[k] for r in subset])) for k in subset[0] if k not in ("sid","frame","profile","seed")}
    if stress and not any(x["active"] for x in results):raise ValueError("No controlled feedback fixture produced repeat evidence")
    record={"run":name,"best_sha256":receipt["weights_sha256"]["best.pt"],"acquisition":acquisition,"feedback":extension,
            "development_identity_tasks":len(cases),"fully_missing_equal_to_reference":True,"known_zero_equal_to_reference":True,
            "scope":"Missing and known-zero per-axis commands evaluated separately in position and rotation across all four sources and public completion. Stress fixture uses artificial sensor values and additional simulated XYZ dispersion.", "tasks":cases,"stress_count":len(results),"stress":results,"summary":summary,"script":sha(Path(__file__))}
    with dest.open("x") as f:json.dump(record,f,indent=2);f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--stress",action="store_true")
    args=p.parse_args();run(args.run,args.stress)

