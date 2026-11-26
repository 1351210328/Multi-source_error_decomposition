"""Fresh end-to-end inference on a gated development episode and its permuted replicas."""
from pathlib import Path
from copy import deepcopy
import importlib.util
import itertools
import random
import sys
import torch
from tools_model import HERE,STAGE,atomic,digest,load_parent
from pairs_for_test import enabled_task

def module():
    folder=HERE/"inverse_runtime_v2"
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location("inverse_release_check",folder/"model.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.SceneModel

@torch.no_grad()
def main():
    D,side,task,uv=enabled_task();u=task[side]["inputs"]
    base,_=load_parent();ck_path=HERE/"runs/inv_v2_delta4_no_gate/epoch_2.pt";raw=torch.load(ck_path,weights_only=True,map_location="cpu")
    fresh=module()(**raw["model_kwargs"]).eval();fresh.load_state_dict(raw["state_dict"],strict=True)
    old=base(u);out=fresh(u);selected=fresh(u,return_diagnostics=True)
    assert torch.equal(old["total"],out["total"])
    # Equality of all public completion structures is checked recursively.
    def same(v,w):
        if isinstance(v,dict):return set(v)==set(w) and all(same(v[k],w[k]) for k in v)
        if torch.is_tensor(v):return torch.equal(v,w)
        if isinstance(v,(tuple,list)):return len(v)==len(w) and all(same(m,n) for m,n in zip(v,w))
        return v==w
    public_other=[k for k in old if k not in ("total","parts","diagnostics")]
    assert all(same(out[k],old[k]) for k in public_other)
    err=float((out["parts"].sum(1)-out["total"]).abs().max());assert err<4e-5
    a=fresh.base_prediction(u)
    fixed,_=load_parent();normal=torch.load(HERE/"runs/c_delta4/epoch_2.pt",weights_only=True)
    fixed.load_state_dict(normal["state_dict"]);before=fixed(u)
    z,ev=uv;step=(raw["state_dict"]["inverse_gain"])*z
    R=out["parts"]-before["parts"];err_proj=float((R[:,2]-step).abs().max())
    assert err_proj<5e-5 and step.norm()>1e-3 and torch.max(abs(R[:,:2]))==0
    assert (R[:,2]+R[:,3]).abs().max()<4e-5
    shuffled=[]
    for i in (11,17,34,93,191):
        x=deepcopy(u);random.Random(i).shuffle(x["support"])
        val=float((fresh(x)["parts"]-out["parts"]).abs().max());shuffled.append(val);assert val<3e-4
    cache=fresh.condition(u);x=dict(u,query=u["query"][:9]);ex=float((fresh(x,support_cache=cache)["parts"]-out["parts"][:9]).abs().max());assert ex<4e-5
    # The independently deployable inverse solver never reads an unobserved value.
    from nonlinear_load import candidate
    h=deepcopy(u);h["scene"]["joint_compliance_rad_per_nm"]={"value":[1e6]*6,"observed_mask":[0]*6}
    masked,q=candidate(h,z);assert not masked.any() and not q.any()
    atomic(HERE/"checks/inverse_selected_v2.json",dict(passed=True,episode_id=task["episode_id"],role="development",
        gain=float(raw["state_dict"]["inverse_gain"]),physical_vector_norm=float(step.norm()),proof_cache_difference=err_proj,
        max_closure_numeric=err,permutations=shuffled,partial_query=ex,public_outputs_equal=public_other,
        weight_sha256=digest(ck_path),frame=D["frame"],profile=D["profile"]))
    print("verified",err,err_proj,shuffled)
if __name__=="__main__":main()

