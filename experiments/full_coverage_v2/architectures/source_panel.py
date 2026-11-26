"""Run one registered paired development panel and emit the per-installation observations."""
import argparse
import json,sys,time
from pathlib import Path
from hashlib import sha256
import torch
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]; SRC=HERE/"source_posterior"
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from inference.predict import load_model_class,json_value
from fast_scene import load_scene
from virtual_metrics import score
from losses import objective


def getnet(path,b):
    net=load_model_class(path)(**b["model_kwargs"])
    net.load_state_dict(b["state_dict"],strict=False);net.eval()
    return net

def metrics(task,pred):
    m=score(task,pred)
    out={"total_mm":m["position_vector_rmse_mm"],"total_deg":m["orientation_geodesic_rmse_deg"],
         "objective":float(objective(task,pred)),"cancellation_mm":m["cancelling_position_error_mm"]}
    for key,sub in m["sources"].items():
        out[key+"_mm"]=sub["error_position_rmse_mm"];out[key+"_deg"]=sub["error_rotvec_rmse_deg"]
    return out,m["completion"]

def check_site(panel):
    torch.set_num_threads(1)
    plan=json.loads((SRC/"DEVELOPMENT_PLAN.json").read_bytes())
    b=torch.load(ROOT/plan["reference_initialization"],weights_only=True)
    base=getnet(HERE/"rebased_geometry",b);new=getnet(SRC,b)
    new.adaptation.load_state_dict({k.split(".",1)[1]:v for k,v in torch.load(SRC/"prefit_adaptation.pt",weights_only=True).items()})
    ids=plan["development_"+panel];rows=[];since=time.time()
    with torch.inference_mode():
        for sid in ids:
            for frame in plan["frames"]:
                scene=load_scene(sid,frame,root=Path(plan["physical_root"]))
                for profile in plan["profiles"]:
                    for n,npose,seed in plan["support_designs"]:
                        task=scene.sample_task(n_support=n,n_query=plan["query_records"],seed=seed,profile=profile,support_poses=npose)
                        public=task["inputs"]; results={};outputs={};timings={}
                        # Alternate evaluation order deterministically.
                        for name,net in ([("base",base),("new",new)] if len(rows)%2==0 else [("new",new),("base",base)]):
                            start=time.perf_counter();z=net(public,return_diagnostics=True);timings[name]=time.perf_counter()-start
                            outputs[name]=z;results[name]=metrics(task,z)
                        diag=outputs["new"]["diagnostics"]["source_covariance"]
                        if profile=="full" or (diag["reason"]!="support_conditioned" and profile=="position_only"):
                            if not torch.equal(outputs["base"]["parts"],outputs["new"]["parts"]):
                                # Some full-output gates can trace altered support-only folds;
                                # assess any discrepancy instead of discarding it.
                                gap=float((outputs["base"]["parts"]-outputs["new"]["parts"]).abs().max())
                            else:gap=0.
                        else:gap=None
                        rows.append(dict(scene=sid,frame=frame,profile=profile,n=n,poses=npose,seed=seed,
                            base=results["base"][0],new=results["new"][0],completion_base=results["base"][1],
                            completion_new=results["new"][1],seconds=timings,diagnostics=diag,
                            maximum_control_delta=gap))
            print(panel,sid,len(rows),round(time.time()-since,2),flush=True)
    dest=SRC/("development_"+panel+".json")
    dest.write_text(json.dumps({"scope":"paired, development only","panel":panel,"rows":rows,
                  "plan":sha256((SRC/"DEVELOPMENT_PLAN.json").read_bytes()).hexdigest()},allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("panel",choices=["A","B"]);check_site(p.parse_args().panel)

