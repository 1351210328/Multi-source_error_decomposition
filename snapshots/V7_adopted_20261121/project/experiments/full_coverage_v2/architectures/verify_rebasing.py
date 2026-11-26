"""Prospective rebasing design, compared to its no-residual ablation on one fixed development panel."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE/"rebased_geometry"),str(HERE.parent/"evaluation"),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from common import projected_records,ROBOTS,SEEDS,task_input,frozen_manifest,ordered_inputs
from model import SceneModel
from nested_geometry_base import SceneModel as NestedGeometry
from release_mixture import SceneModel as Release
from cohort import stratified
from fast_scene import load_scene
from virtual_metrics import score
from losses import objective

def average(table):
    return {k:float(np.mean([row[k] for row in table])) for k in table[0]}

def main():
    torch.set_num_threads(1)
    ck=ROOT/"deployment/strict_growth_1200_v012_s41/best.pt"; ckpt=torch.load(ck,weights_only=True)
    models={"release":Release(**ckpt["model_kwargs"]),"nested":NestedGeometry(**ckpt["model_kwargs"]),
            "G_only":SceneModel(**ckpt["model_kwargs"],residual_expert=False),"G_plus_U":SceneModel(**ckpt["model_kwargs"])}
    for name,net in models.items():
        inc=net.load_state_dict(ckpt["state_dict"],strict=name=="release")
        assert not inc.unexpected_keys
        net.eval()
    real=[];manifest=frozen_manifest();records=projected_records(manifest,"development")
    with torch.inference_mode():
        for site in ROBOTS:
            ids=manifest[site]["partitions"]["development"];truth=np.array([records[site][i]["y"] for i in ids])
            for seed in SEEDS:
                support=manifest[site]["support_order"][str(seed)][:64]
                assert set(support+ids).isdisjoint(manifest[site]["partitions"]["test"])
                public=ordered_inputs(task_input(site,support,ids,records[site]));vals={}
                for name,net in models.items():
                    out=net(public,return_diagnostics=True)
                    vals[name]=float(np.abs(out["total"][:,:3].numpy()-truth).mean())
                    if "empirical_bayes_prior_share_per_query" in out["diagnostics"]:
                        assert set(out["diagnostics"]["empirical_bayes_prior_share_per_query"])=={1.}
                real.append(dict(site=site,seed=seed,mae_mm=vals))
            print(site,average([r["mae_mm"] for r in real if r["site"]==site]),flush=True)
    archive=json.loads((ROOT/"experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json").read_bytes())
    scenes=stratified(archive["entries"],"development",4,6551)
    bench=[];grad_tasks=[]
    with torch.inference_mode():
        for sid in scenes:
            for frame in ("scene","actual_base"):
                scene=load_scene(sid,frame,root=Path(archive["physical_root"]))
                for prof in ("full","position_only","mixed"):
                    for seed in (17,41):
                        task=scene.sample_task(n_support=32,n_query=24,seed=seed,profile=prof,support_poses=16)
                        pub=task["inputs"]
                        vals={}
                        for name,net in models.items():
                            out=net(pub,return_diagnostics=True)
                            assert torch.isfinite(out["parts"]).all() and torch.allclose(out["total"],out["parts"].sum(1))
                            m=score(task,out)
                            v={"total_position_rmse_mm":m["position_vector_rmse_mm"],"total_angle_rmse_deg":m["orientation_geodesic_rmse_deg"]}
                            for source,sub in m["sources"].items():
                                v[source+"_position_rmse_mm"]=sub["error_position_rmse_mm"]
                                v[source+"_rotvec_rmse_deg"]=sub["error_rotvec_rmse_deg"]
                            v["joint_objective"]=float(objective(task,out))
                            vals[name]=v
                            if name=="G_plus_U" and prof in ("mixed","position_only"):
                                w=out["diagnostics"].get("geometry_update_weights",[0,0])
                                if len(grad_tasks)<10 and (w[-1]>0 or len(grad_tasks)<2):grad_tasks.append(task)
                            if prof=="full" and name!="release":
                                assert vals[name]==vals["release"]
                        bench.append(dict(scene=sid,frame=frame,profile=prof,seed=seed,metrics=vals))
    sim={k:average([r["metrics"][k] for r in bench]) for k in models}
    res={}
    for name in ("G_only","G_plus_U"):
        net=models[name].train()
        for task in grad_tasks:
            pub=task["inputs"];cache=net.prepare_training_support(pub)
            out=net(pub,support_cache=cache);loss=objective(task,out)
            assert torch.isfinite(loss)
            loss.backward()
        res[name]={n:None if p.grad is None else float(p.grad.norm()) for n,p in net.named_parameters()
                   if n.startswith(("block_prior.","nested_gate.","local."))}
        assert sum(v for n,v in res[name].items() if n.startswith("block_prior.") and v is not None)>0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    report={"source_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in (HERE/"rebased_geometry").glob("*.py")},
            "checkpoint_sha256":sha256(ck.read_bytes()).hexdigest(),"python":sys.executable,"torch":str(torch.__version__),
            "scope":"Initial geometry branches on frozen v012 weights, development only, no new training or tests scored",
            "real_summary":{s:average([r["mae_mm"] for r in real if r["site"]==s]) for s in ROBOTS},
            "real_cells":real,"virtual_scene_ids":scenes,"virtual_summary":sim,"virtual_cells":bench,
            "actual_supervised_gradient_norms":res,"gradient_task_count":len(grad_tasks)}
    (HERE/"rebasing_initial_development.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("virtual",json.dumps(sim),"gradient",json.dumps(res),flush=True)

if __name__=="__main__":main()

