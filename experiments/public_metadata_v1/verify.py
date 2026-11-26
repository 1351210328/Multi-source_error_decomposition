"""Paired development-only validation of the acquisition-input representation and variance path."""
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
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments"/"v001")]
from audit.training_partitions import verify_completed
from cohort import stratified
from fast_scene import load_scene
from inference.export_selected import local_dependencies
from inference.predict import load_model_class
from inference.observability import ordered_inputs
from inference.runtime_schema import apply_acquisition_contract
from virtual_metrics import score


def construct(run,scratch):
    q=ROOT/"runs"/run;proof=verify_completed(q)
    folder=scratch/"code";folder.mkdir()
    for p in local_dependencies(q/"code"):shutil.copy2(p,folder/p.name)
    overlay=apply_acquisition_contract(folder)
    bundle=torch.load(q/"best.pt",weights_only=True)
    old,new=[load_model_class(p)(**bundle["model_kwargs"]).eval() for p in (q/"code",folder)]
    for net in (old,new):net.load_state_dict(bundle["state_dict"])
    return old,new,proof,overlay


def precision(x):return {"value":x,"observed_mask":int(x is not None)}


def jitter(task,rng):
    """16 exact condition cells, 2 observations per category in each: 64 actual support records."""
    t=deepcopy(task);samples=[]
    for row in task["inputs"]["support"]:
        center=np.array(row["total_position_error_mm"])
        for sensor,spread in (("instrument-A",.02),("instrument-B",1.5)):
            for repeat in range(2):
                v=deepcopy(row);v["measurement_method"]=precision(sensor)
                v["measurement_precision_mm"]=precision(None)
                v["total_position_error_mm"]=(center+rng.normal(0,spread,3)).tolist()
                v["repeat_index"]=precision(repeat+1)
                samples.append(v)
    t["inputs"]["support"]=samples
    pooled=deepcopy(t)
    for record in pooled["inputs"]["support"]:record["measurement_method"]=precision("synthetic_gaussian_observation")
    return t,pooled


def main(name,stress):
    manifest=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
    cohort=json.loads(manifest.read_bytes())
    ids=stratified(cohort["entries"],"development",8,6551)
    destination=HERE/(name+("_stress" if stress else "_identity")+".json")
    if destination.exists():raise FileExistsError(destination)
    checks=[];perturbed=[]
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as scratch,torch.inference_mode():
        old,new,proof,overlay=construct(name,Path(scratch))
        for i,sid in enumerate(ids):
            for frame in ("scene","actual_base"):
                scene=load_scene(sid,frame,root=Path(cohort["physical_root"]))
                for profile in ("full","scene_hidden","load_hidden","position_only","mixed","orientation_hidden"):
                    t=scene.sample_task(n_support=16,n_query=16,seed=29,profile=profile,support_poses=16)
                    public=ordered_inputs(t["inputs"])
                    ref=old(public);out=new(public)
                    if not torch.equal(ref["total"],out["total"]) or not torch.equal(ref["parts"],out["parts"]):
                        raise ValueError("Overlay affected a published-domain prediction")
                    for area in ("scene","load_groups"):
                        def comparable(z):
                            from inference.predict import json_value
                            return json_value(z["completion"][area])
                        if comparable(out)!=comparable(ref):raise ValueError("Completion changed in the frozen domain")
                    checks.append([sid,frame,profile])
                    if not stress or profile not in ("full","position_only"):continue
                    for seed in (17,41,67):
                        task,pool=jitter(t,np.random.default_rng(np.random.SeedSequence([i,seed])))
                        z=new(ordered_inputs(task["inputs"]),return_diagnostics=True)
                        base=new(ordered_inputs(pool["inputs"]),return_diagnostics=True)
                        d=z["diagnostics"]["acquisition_evidence"];null=base["diagnostics"]["acquisition_evidence"]
                        if not d["active"] or null["active"]:raise ValueError("Availability-conditioned variance check failed")
                        a,b=score(task,z),score(pool,base)
                        perturbed.append(dict(sid=sid,frame=frame,profile=profile,seed=seed,
                            labeled_rmse=a["position_vector_rmse_mm"],pooled_rmse=b["position_vector_rmse_mm"],
                            labeled_unknown_rmse=a["sources"]["unknown"]["error_position_rmse_mm"],
                            pooled_unknown_rmse=b["sources"]["unknown"]["error_position_rmse_mm"],
                            output_change=float((z["total"]-base["total"]).abs().max())))
    groups=defaultdict(list)
    for r in perturbed:groups[r["frame"]+"|"+r["profile"]].append(r)
    summary={k:{m:float(np.mean([x[m] for x in values])) for m in ("labeled_rmse","pooled_rmse","labeled_unknown_rmse","pooled_unknown_rmse","output_change")} for k,values in groups.items()}
    destination.write_text(json.dumps({"run":name,"base_checkpoint":proof["weights_sha256"]["best.pt"],"overlay":overlay,
              "identity_cases":len(checks),"identity_exact_for_all_outputs":True,"covered":checks,
              "stress_scope":"Prespecified artificial observational noise; synthetic shared baseline repeated within pose and load, no real instrument claims",
              "stress_cases":len(perturbed),"observational_summary":summary,"paired":perturbed},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--stress",action="store_true")
    a=p.parse_args();torch.set_num_threads(1);main(a.run,a.stress)
