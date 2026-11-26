"""Decompose the initial frozen-checkpoint response on the already registered real development pool."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE/"conditional_simplex"),str(HERE.parent/"evaluation")]
from common import projected_records,ROBOTS,SEEDS,task_input,frozen_manifest,ordered_inputs
from model import SceneModel as Candidate
from release_mixture import SceneModel as Release
from physical_model import SceneModel as Physical


def main():
    torch.set_num_threads(1)
    checkpoint=ROOT/"deployment/strict_growth_1200_v012_s41/best.pt"
    bundle=torch.load(checkpoint,weights_only=True)
    ref=Release(**bundle["model_kwargs"]).eval();ref.load_state_dict(bundle["state_dict"])
    second=Candidate(**bundle["model_kwargs"],local_expert=False).eval()
    core=Candidate(**bundle["model_kwargs"]).eval()
    for m in (second,core):m.load_state_dict(bundle["state_dict"],strict=False)
    manifest=frozen_manifest(); records=projected_records(manifest,"development")
    runs={}
    with torch.inference_mode():
        for site in ROBOTS:
            ids=manifest[site]["partitions"]["development"]
            truth=np.array([records[site][i]["y"] for i in ids])
            saved=[]
            for seed in SEEDS:
                supp=manifest[site]["support_order"][str(seed)][:64]
                assert set(ids).isdisjoint(supp) and set(ids+supp).isdisjoint(manifest[site]["partitions"]["test"])
                q=ordered_inputs(task_input(site,supp,ids,records[site]))
                old=ref(q,return_diagnostics=True); p=Physical.forward(core,q)["total"][:,:3]
                direct,u,_=core._experts(q)
                twin=second(q,return_diagnostics=True); trial=core(q,return_diagnostics=True)
                predictions={"release":old["total"][:,:3],"physical":p,"geometry":direct,
                             "geometry_plus_kernel":direct+u,"two_experts":twin["total"][:,:3],
                             "three_experts":trial["total"][:,:3]}
                scores={k:float(np.abs(v.numpy()-truth).mean()) for k,v in predictions.items()}
                diagnostics=trial["diagnostics"]
                saved.append(dict(seed=seed,axis_mae_mm=scores,
                    kernel_correction_l2_mm=float(u.norm(dim=1).mean()),
                    physical_geometry_l2_mm=float((p-direct).norm(dim=1).mean()),
                    release_geometry_weight=old["diagnostics"]["direct_weight"],
                    beta=diagnostics["direct_weight"],
                    local_residual_weight=float(np.mean(diagnostics["local_residual_weight_per_query"]))))
            keys=saved[0]["axis_mae_mm"]; summary={k:float(np.mean([s["axis_mae_mm"][k] for s in saved])) for k in keys}
            runs[site]={"mean_across_five_support_seeds":summary,
                "average_release_geometry_weight":float(np.mean([s["release_geometry_weight"] for s in saved])),
                "average_three_expert_geometry_weight":float(np.mean([s["beta"] for s in saved])),
                "average_local_residual_weight":float(np.mean([s["local_residual_weight"] for s in saved])),
                "mean_local_correction_l2_mm":float(np.mean([s["kernel_correction_l2_mm"] for s in saved])),
                "cells":saved}
            print(site,json.dumps(runs[site]["mean_across_five_support_seeds"]),runs[site]["average_local_residual_weight"],flush=True)
    (HERE/"initial_real_development.json").write_text(json.dumps({"scope":"Untrained fusion branches at released initial weights; registered existing real development only; no candidate eligibility is asserted","budget":64,"seeds":SEEDS,"runs":runs},indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()

