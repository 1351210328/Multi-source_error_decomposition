"""Nonblind installation checks for observed-value constraints and zero-parent equivalence."""
from copy import deepcopy
from collections import defaultdict
import torch
from tools_model import HERE,FC,ROOT,load_parent,truth,atomic
from fast_scene import load_scene
import json

def main():
    net,_=load_parent()
    bank=json.loads((ROOT/"experiments/scale_plan_v1/strict_standard/physical_cohort.json").read_bytes())
    sid=next(x for x,d in bank["entries"].items() if d["split"]=="development")
    cells=[];grad=0.
    for frame in ("scene","actual_base"):
        scene=load_scene(sid,frame,root=ROOT/"production/strict_v1")
        for profile in ("mixed","full","position_only"):
            t=scene.sample_task(n_support=32,n_query=16,seed=31,profile=profile,support_poses=16)
            u=t["inputs"];z=net(u);old=net.base_prediction(u)
            assert torch.equal(z["total"],old["total"]) and torch.equal(z["parts"],old["parts"])
            feat,mov,vec=net.encode_refinement(u,z["parts"])
            was=net.allocation.weights[-1].weight.detach().clone()
            with torch.no_grad():net.allocation.weights[-1].weight.fill_(.016)
            try:
                altered=net(u);delta=altered["parts"]-old["parts"]
                assert torch.equal(altered["total"],old["total"]) and torch.max(abs(altered["total"]-altered["parts"].sum(1)))<5e-5
                assert torch.max(abs(delta[:,:3]*(mov==0)[:,:,None]))==0.
                if frame=="actual_base":assert torch.equal(z["parts"][:,0],altered["parts"][:,0])
                cache=net.condition(u);cached=net(u,support_cache=cache)
                assert torch.allclose(cached["parts"],altered["parts"],atol=5e-5)
                partial=dict(u,query=u["query"][:8]);split=net(partial,support_cache=cache)
                assert torch.allclose(split["parts"],altered["parts"][:8],atol=5e-5)
                perm=dict(u,support=list(reversed(u["support"])))
                assert torch.allclose(net(perm)["parts"],altered["parts"],atol=5e-5)
                out={"frame":frame,"profile":profile,"eligible_fraction":float((mov>0).float().mean()),"paired_observational_norm":float(vec.norm()),"allocation_norm":float(delta.detach().norm())}
            finally:
                with torch.no_grad():net.allocation.weights[-1].weight.copy_(was)
            pred=net(u);(pred["parts"]-truth(t)).square().mean().backward()
            grad+=float(net.allocation.weights[-1].weight.grad.norm());net.zero_grad()
            cells.append(out)
    assert grad>0
    atomic(HERE/"checks/interface.json",dict(passed=True,cells=cells,nonzero_grad_norm_sum=grad,development_sid=sid))
    print("verified",grad)
if __name__=="__main__":main()
