"""Record a symmetric geometry-prior sensitivity study, without fitting any robot-specific rule."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE/"evidence_geometry"),str(HERE.parent/"evaluation"),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from common import projected_records,ROBOTS,SEEDS,task_input,frozen_manifest,ordered_inputs
from cached_connection import CachedConnectionPrior
from geometry_prior import GeometryPrior
from cohort import stratified
from fast_scene import load_scene

SCALES={"released":(1,1,1,1),"uniform_half":(.5,.5,.5,.5),"uniform_double":(2,2,2,2),
        "rotation_half":(1,.5,1,1),"rotation_double":(1,2,1,1),
        "flex_quarter":(1,1,.25,1),"flex_quadruple":(1,1,4,1),
        "affine_quarter":(1,1,1,.25),"affine_quadruple":(1,1,1,4)}


def main():
    torch.set_num_threads(1)
    head=CachedConnectionPrior()
    weights=torch.load(ROOT/"deployment/strict_growth_1200_v012_s41/best.pt",weights_only=True)["state_dict"]
    head.load_state_dict({k[7:]:v for k,v in weights.items() if k.startswith("direct.")})
    prior=GeometryPrior()
    cases=[]
    manifest=frozen_manifest();sources=projected_records(manifest,"development")
    for site in ROBOTS:
        m=manifest[site];ids=m["partitions"]["development"];truth=np.array([sources[site][i]["y"] for i in ids])
        for seed in SEEDS:
            support=m["support_order"][str(seed)][:64]
            cases.append(("real|"+site,str(seed),ordered_inputs(task_input(site,support,ids,sources[site])),truth))
    archive=json.loads((ROOT/"experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json").read_bytes())
    test_scenes=stratified(archive["entries"],"development",6,6551)
    for sid in test_scenes:
        for frame in ("scene","actual_base"):
            sc=load_scene(sid,frame,root=Path(archive["physical_root"]))
            for seed in (17,41):
                t=sc.sample_task(n_support=64,n_query=32,seed=seed,profile="position_only",support_poses=32)
                tar=np.array([r["total_position_mean_mm"] for r in t["targets"]["query"]])
                cases.append(("virtual|"+frame,sid+"|"+str(seed),ordered_inputs(t["inputs"]),tar))
    all_results=[]
    with torch.inference_mode():
        for domain,key,public,truth in cases:
            n=len(public["support"]);D=head.design(public);labels=prior.labels(D)
            if labels is None:
                # Published virtual descriptors can use the approved sparse fallback.
                b=head.fit_design(public,D)
                fallback=(D[n:]@b["beta"]).cpu().numpy()
                baseline=float(np.abs(fallback-truth).mean())
                all_results.append(dict(domain=domain,key=key,source_columns=D.shape[-1],mae={**{k:baseline for k in SCALES},"empirical_bayes":baseline},eb_scales=None))
                continue
            errors={}
            for label,scales in SCALES.items():
                mult=D.new_tensor(scales)[labels];design=D*mult
                coeff=head.fit_design(public,design)["beta"]
                pred=(design[n:]@coeff).cpu().numpy()
                errors[label]=float(np.abs(pred-truth).mean())
            _,eb,cache=prior.run(head,public)
            errors["empirical_bayes"]=float(np.abs(eb[n:].cpu().numpy()-truth).mean())
            all_results.append(dict(domain=domain,key=key,source_columns=D.shape[-1],mae=errors,
                                    eb_scales=cache[2].tolist(),effective_dimensions=cache[3][0].tolist()))
    summary={}
    for domain in sorted({r["domain"] for r in all_results}):
        matched=[r for r in all_results if r["domain"]==domain]
        summary[domain]={k:float(np.mean([r["mae"][k] for r in matched])) for k in matched[0]["mae"]}
    (HERE/"geometry_prior_sweep.json").write_text(json.dumps({
     "scope":"Fixed symmetric scale perturbations; analytic geometry predictions only, not fused output. Existing development inputs only.",
     "metric":"mean absolute XYZ component error, mm, within task then mean across the listed tasks",
     "scales":SCALES,"chosen_virtual_scenes":test_scenes,"summary":summary,"cells":all_results},indent=2,allow_nan=False)+"\n")
    for k,v in summary.items():print(k,[round(vv,6) for vv in v.values()],flush=True)

if __name__=="__main__":main()

