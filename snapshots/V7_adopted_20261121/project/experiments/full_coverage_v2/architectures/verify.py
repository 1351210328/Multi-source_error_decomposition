"""Development-only algebra, cache, data-boundary and gradient checks for the two fusion variants."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=HERE/"conditional_simplex"
sys.path[:0]=[str(SRC),str(ROOT),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from conditional_risk import solve_triangle
from model import SceneModel
from physical_model import SceneModel as PhysicalModel
from release_mixture import SceneModel as Release, canonical_support
from cohort import stratified
from fast_scene import load_scene
from inference.predict import json_value
from losses import objective


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def qptest():
    torch.manual_seed(179)
    n=16
    X=torch.randn(n,2,2,dtype=torch.double)
    H=X.transpose(1,2)@X+torch.eye(2,dtype=torch.double)[None]*.02
    b=torch.randn(n,2,dtype=torch.double)
    cap=torch.rand(n,dtype=torch.double);cap[0]=0
    result=solve_triangle(H,b,cap,True)
    triangle=[]
    for k in range(101):
        for j in range(k+1):triangle.append((k/100,j/100))
    grid=cap[:,None,None]*torch.tensor(triangle,dtype=torch.double)[None]
    def risk(x):return .5*((x@H)*x).sum(-1)-(x*b[:,None]).sum(-1)
    gap=risk(result[:,None])[:,0]-risk(grid).min(1).values
    assert gap.max()<1e-10 and (result[:,1]>=0).all() and (result[:,1]<=result[:,0]+1e-10).all() and (result[:,0]<=cap+1e-10).all()
    return float(gap.max())


def delta(a,b):
    return float((a-b).abs().max())


def main():
    torch.set_num_threads(1)
    manifest=json.loads((ROOT/"deployment/selected.json").read_bytes()); release=Path(manifest["directory"])
    bundle=torch.load(release/"best.pt",weights_only=True)
    args=bundle["model_kwargs"]; weights=bundle["state_dict"]
    source_hash={p.name:digest(p) for p in sorted(SRC.glob("*.py"))}
    ref=Release(**args).eval();ref.load_state_dict(weights)
    bank=json.loads((ROOT/"experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json").read_bytes())
    sid=stratified(bank["entries"],"development",1,7984)[0]
    scene=load_scene(sid,"scene",root=Path(bank["physical_root"]))
    task=scene.sample_task(n_support=16,n_query=16,seed=29,profile="mixed",support_poses=12)
    public=task["inputs"];full=scene.sample_task(n_support=16,n_query=8,seed=29,profile="full",support_poses=12)["inputs"]
    for row in public["query"]:
        assert "total_position_error_mm" not in row
    metrics={"exact_qp_max_gap_vs_5151_point_grid":qptest(),"variants":{},"development_scene":sid,
             "release_weights":digest(release/"best.pt"),"source_hash":source_hash,"python":sys.executable,
             "torch":str(torch.__version__)}
    for local in (False,True):
        net=SceneModel(**args,local_expert=local).eval()
        missing=net.load_state_dict(weights,strict=False)
        assert not missing.unexpected_keys and all(k.startswith(("fusion.","local.")) for k in missing.missing_keys)
        with torch.no_grad():
            full_out=net(full)
            assert torch.equal(full_out["parts"],ref(full)["parts"])
            start=perf_counter();baseline=net(public,return_diagnostics=True);elapsed=perf_counter()-start
            cache=net.condition(public)
            cached=net(public,support_cache=cache)
            assert torch.equal(baseline["parts"],cached["parts"])
            flip=deepcopy(public);flip["support"]=list(reversed(flip["support"]))
            assert torch.equal(net(flip,support_cache=cache)["parts"],cached["parts"])
            split_at=7
            chunks=[net(dict(public,query=public["query"][:split_at]),support_cache=cache)["parts"],
                    net(dict(public,query=public["query"][split_at:]),support_cache=cache)["parts"]]
            chunk_delta=delta(torch.cat(chunks),cached["parts"])
            assert chunk_delta<5e-5
            known=deepcopy(public)
            for r in known["support"]:
                r["joint_feedback_deg"]={"observed_mask":[1,0,1,0,1,0],"value":[x if j%2==0 else None for j,x in enumerate(r["command_joint_deg"])]}
            kd=delta(net(known)["parts"],cached["parts"])
            assert kd<5e-5
            for value in known["support"]:
                value["joint_feedback_deg"]={"observed_mask":1,"value":value["command_joint_deg"][:]}
            assert delta(net(known)["parts"],cached["parts"])<5e-5
            changed=deepcopy(public);changed["support"][0]["total_position_error_mm"][0]+=.005
            try: net(changed,support_cache=cache)
            except ValueError: pass
            else: raise AssertionError("stale observations accepted")
            # A category ID can join records; it is never a weight or a metric.
            mapping={t:f"anon_{len(public['load_groups'])-j}" for j,t in enumerate(public["load_groups"])}
            renamed=deepcopy(public)
            renamed["load_groups"]={mapping[t]:v for t,v in renamed["load_groups"].items()}
            for row in renamed["support"]+renamed["query"]:row["load_group"]=mapping[row["load_group"]]
            id_delta=delta(net(renamed)["parts"],cached["parts"])
            assert id_delta<1e-4
            base=PhysicalModel.forward(net,canonical_support(public))
            assert json_value(base["completion"])==json_value(cached["completion"])
            assert torch.allclose(baseline["parts"].sum(1),baseline["total"],atol=1e-6)
            reference_values=ref.direct(public)["residual_mm"]
            new_values,_=net.direct.evaluate(public)
            assert torch.equal(reference_values,new_values)
            rot_delta=delta(base["parts"][:,:,3:],cached["parts"][:,:,3:])
            assert rot_delta==0
            beta=torch.tensor(baseline["diagnostics"]["direct_weight_per_query"])
            eta=torch.tensor(baseline["diagnostics"]["local_residual_weight_per_query"])
            assert (eta>=0).all() and (eta<=beta+1e-6).all() and (beta<=1).all()
            lat=[]
            for _ in range(5):
                start=perf_counter();net(public,support_cache=cache);lat.append(perf_counter()-start)
        net.train()
        state=net.prepare_training_support(public)
        out=net(public,support_cache=state)
        loss=(out["total"].square().mean()+out["parts"].square().mean())
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        # A projection on a face can legitimately be locally constant. Include
        # the fixed public position-only development episode for an independent interior case.
        interior=json.loads((ROOT/'inference/checks/public_position_only.json').read_bytes())
        interior_out=net(interior)
        (interior_out['total'].square().mean()+interior_out['parts'].square().mean()).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        maxgrad={a:sum(float(p.grad.norm()) for name,p in net.named_parameters()
                      if name.startswith(a) and p.grad is not None) for a in ("local.","fusion.","obs.","hyper.","unknown.","direct.")}
        assert maxgrad["fusion."]>0 and maxgrad["obs."]>0
        with torch.no_grad(): next(net.parameters()).add_(1.e-8)
        try: net(public,support_cache=state)
        except ValueError: pass
        else: raise AssertionError("stale optimizer cache accepted")
        metrics["variants"]["three_experts" if local else "two_experts"]={
           "load_missing":missing.missing_keys,"max_chunk_delta":chunk_delta,
           "max_mask_zero_feedback_delta":kd,"max_nominal_group_renaming_delta":id_delta,
           "rotation_unchanged_delta":rot_delta,"closure":True,"inference_seconds":elapsed,
           "cached_inference_median_s":float(np.median(lat)),"train_gradient_norm_sums":maxgrad,
           "beta_range":[float(beta.min()),float(beta.max())],"eta_range":[float(eta.min()),float(eta.max())]}
    (HERE/"forward_checks.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics["variants"],ensure_ascii=False))


if __name__=="__main__":main()

