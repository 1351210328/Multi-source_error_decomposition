"""Check nested geometry updates, including actual anchors and update weights on registered development tasks."""
from pathlib import Path
import json
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE/"evidence_geometry"),str(HERE.parent/"evaluation"),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from common import projected_records,ROBOTS,SEEDS,task_input,frozen_manifest,ordered_inputs
from model import SceneModel
from release_mixture import SceneModel as Release
from cohort import stratified
from fast_scene import load_scene


def main():
    torch.set_num_threads(1)
    b=torch.load(ROOT/"deployment/strict_growth_1200_v012_s41/best.pt",weights_only=True)
    net=SceneModel(**b["model_kwargs"]);inc=net.load_state_dict(b["state_dict"],strict=False);net.eval()
    assert not inc.unexpected_keys and all(n.startswith(("block_prior.","nested_gate.","local.")) for n in inc.missing_keys)
    base=Release(**b["model_kwargs"]);base.load_state_dict(b["state_dict"]);base.eval()
    manifest=frozen_manifest();records=projected_records(manifest,"development");cells=[]
    with torch.no_grad():
        for site in ROBOTS:
            ids=manifest[site]["partitions"]["development"];truth=np.array([records[site][j]["y"] for j in ids])
            for seed in SEEDS:
                s=manifest[site]["support_order"][str(seed)][:64]
                q=ordered_inputs(task_input(site,s,ids,records[site]))
                pred=net(q,return_diagnostics=True);old=base(q,return_diagnostics=True)
                diag=pred["diagnostics"]
                assert abs(diag["direct_weight"]-old["diagnostics"]["direct_weight"])<1e-6
                assert torch.isfinite(pred["total"]).all() and torch.allclose(pred["parts"].sum(1),pred["total"])
                cells.append(dict(site=site,seed=seed,v012=float(np.abs(old["total"][:,:3].numpy()-truth).mean()),
                        nested=float(np.abs(pred["total"][:,:3].numpy()-truth).mean()),
                        weights=diag["geometry_update_weights"],scales=diag["geometry_block_scales"]))
    summary={s:{k:np.mean([r[k] for r in cells if r["site"]==s],axis=0).tolist() for k in
                ("v012","nested","weights","scales")} for s in ROBOTS}
    registry=json.loads((ROOT/"experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json").read_bytes())
    scenes=stratified(registry["entries"],"development",4,6551)
    profiles=("position_only","mixed","full");vir=[];captured=None
    with torch.no_grad():
        for sid in scenes:
            for frame in ("scene","actual_base"):
                scene=load_scene(sid,frame,root=Path(registry["physical_root"]))
                for profile in profiles:
                    task=scene.sample_task(n_support=32,n_query=24,profile=profile,seed=29,support_poses=16)
                    q=task["inputs"];truth=np.array([r["total_position_mean_mm"] for r in task["targets"]["query"]])
                    out=net(q,return_diagnostics=True);old=base(q)
                    diff=float((out["parts"]-old["parts"]).abs().max())
                    weight=out["diagnostics"]["geometry_update_weights"]
                    if profile=="full" or sum(weight)==0:assert diff<2e-5
                    if sum(weight)>0 and captured is None: captured=q
                    vir.append(dict(scene=sid,frame=frame,profile=profile,weights=weight,max_change_mm_or_deg=diff,
                        v012=float(np.abs(old["total"][:,:3].numpy()-truth).mean()),
                        nested=float(np.abs(out["total"][:,:3].numpy()-truth).mean())))
    public=json.loads((ROOT/"inference/checks/public_position_only.json").read_bytes())
    if captured is None:captured=public
    with torch.no_grad():
        cache=net.condition(captured);check=net(captured);again=net(captured,support_cache=cache)
        assert torch.equal(check["parts"],again["parts"])
        rev=dict(captured,support=list(reversed(captured["support"])))
        assert torch.equal(net(rev,support_cache=cache)["parts"],again["parts"])
        left=len(captured["query"])//2
        merger=torch.cat([net(dict(captured,query=captured["query"][a:b]),support_cache=cache)["parts"] for a,b in
                          ((0,left),(left,len(captured["query"])))])
        max_chunk=float((merger-again["parts"]).abs().max());assert max_chunk<4e-5
        err=np.max([abs(c["v012"]-c["nested"]) for c in vir if c["profile"]=="full"])
    net.train()
    # Every new geometry branch has an ordinary supervised differentiable pathway:
    # log it directly as well as its selectively admitted primary-output gradient.
    q=captured;ctx=net.prepare_training_support(q);out=net(q,support_cache=ctx)
    (out["parts"].square().mean()+out["total"].square().mean()).backward()
    def grad():return {name:None if p.grad is None else float(p.grad.norm()) for name,p in net.named_parameters()
                        if name.startswith(("block_prior.","nested_gate.","local."))}
    effective=grad()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    net.zero_grad(set_to_none=True)
    direct,steps,_=net._bank(q)
    (direct[:,None,:]+steps).square().mean().backward();bank=grad()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    out={"scope":"untrained initialization with selected v012 weights on independent development episodes only",
         "missing_warmstart_keys":inc.missing_keys,"real_summary":summary,"real_cells":cells,"virtual_cells":vir,
         "virtual_mean":{"released":float(np.mean([r["v012"] for r in vir])),"nested":float(np.mean([r["nested"] for r in vir]))},
         "input_override_delta_complete":err,"max_chunk_delta":max_chunk,
         "training_gradient_ordinary_primary":effective,"training_gradient_expert_check":bank}
    (HERE/"nested_geometry_initial_development.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"real":summary,"virtual":out["virtual_mean"],"active_virtual":sum(sum(r["weights"])>0 for r in vir),
          "ordinary_grad":effective,"expert_grad":bank}),flush=True)

if __name__=="__main__":main()

