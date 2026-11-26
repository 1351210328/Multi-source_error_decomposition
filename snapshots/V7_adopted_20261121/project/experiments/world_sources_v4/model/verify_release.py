"""Public CLI-equivalent end-to-end regression for the frozen world release."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from collect import HERE,RELEASE,write,dh,scene_ids,open_world,episodes
from inference.predict import FrozenScenePredictor

def main():
    torch.set_num_threads(1)
    current=FrozenScenePredictor(HERE/"best.pt");old=FrozenScenePredictor(RELEASE)
    actual=current.model.state_dict();reference=old.model.state_dict()
    assert set(actual)-set(reference)=={"source_coefficients"}
    assert all(torch.equal(actual[k],v) for k,v in reference.items())
    ref=[];maxe=0.;diff=0.;rows=0
    ids=list(scene_ids("development"))
    for i,n in enumerate((8,16,32,64,128,256)):
        scene=open_world(ids[17*i],expected_split="development")
        e=episodes(scene,n,1988033,profile="mixed",layout="paired")[0]
        pub=e.task(e.query_rows[:31])["inputs"]
        cache=current.condition(pub);c=current.predict(pub,cache);direct=current.predict(pub);p=old.predict(pub,old.condition(pub))
        if c["completion"]!=p["completion"]:raise ValueError("Completion regression")
        for z,d,b in zip(c["query"],direct["query"],p["query"]):
            if z["total"]!=b["total"]:raise ArithmeticError("Total changed")
            for k in ("position_mean_mm","orientation_rotvec_deg"):
                sums=np.sum([v[k] for v in z["contributions"].values()],axis=0)
                maxe=max(maxe,float(np.abs(sums-z["total"][k]).max()))
                for key in z["contributions"]:
                    diff=max(diff,float(np.abs(np.array(d["contributions"][key][k])-z["contributions"][key][k]).max()))
            rows+=1
        ref.append({"scene":scene.physical_id,"n_support":n,"queries":len(c["query"])})
    bad=deepcopy(pub);bad["scene"]["coordinate_system"]["output_frame"]="actual_base"
    try:current.model(bad)
    except ValueError as err:assert "world" in str(err)
    else:raise ValueError("Base-frame inference was accepted")
    if maxe>5e-5 or diff>5e-5:raise ArithmeticError("Interface regression")
    write(HERE/"release_verification.json",{"checkpoint":dh(HERE/"best.pt"),"all_original_tensors_equal":True,"public_total_exact":True,
            "public_completion_identical":True,"world_only":True,"queries":rows,"six_support_budgets":ref,
            "public_four_source_closure_max_abs":maxe,"public_cached_vs_direct_max_source_difference":diff})
if __name__=="__main__":main()
