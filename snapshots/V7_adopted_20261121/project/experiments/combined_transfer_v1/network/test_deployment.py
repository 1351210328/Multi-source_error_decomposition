"""Verify v012 through the deployed public API on real exported simulator fields."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"production"))
from fast_scene import load_scene
from inference.predict import FrozenScenePredictor,load_model_class
sys.path.remove(str(HERE)) if str(HERE) in sys.path else None


def main():
    torch.set_num_threads(1);torch.manual_seed(17)
    inventory=json.loads((ROOT/"manifests/strict_stage2_pool.json").read_bytes())
    sid=next(k for k,r in inventory["entries"].items() if r["split"]=="development")
    scene=load_scene(sid,"scene",root=ROOT/"production"/"strict_v1")
    data=scene.sample_task(n_support=64,n_query=8,seed=29,episode=0,profile="full",missing_rate=.5,support_poses=32)["inputs"]
    results=[]
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder:
        checkpoint=Path(folder)/"test.pt"
        torch.save({"state_dict":load_model_class(HERE)().state_dict()},checkpoint)
        predictor=FrozenScenePredictor(checkpoint,HERE)
        for profile in ("full","hidden_mass","one_anchor"):
            public=deepcopy(data)
            for i,fields in enumerate(public["load_groups"].values()):
                if profile=="hidden_mass" or (profile=="one_anchor" and i):
                    fields["mass_kg"]={"value":None,"observed_mask":0}
            direct=predictor.predict(public)
            rev=dict(public,support=list(reversed(public["support"])))
            if predictor.predict(rev)["query"]!=direct["query"]:
                raise ValueError("Public output changed on a support permutation")
            cache=predictor.condition(rev)
            first=deepcopy(public);first["query"]=first["query"][:1]
            subset=predictor.predict(first,support_cache=cache)
            difference=max(abs(x-y) for k in ("position_mean_mm","orientation_rotvec_deg") for x,y in
                zip(direct["query"][0]["total"][k],subset["query"][0]["total"][k]))
            if difference>2e-5:raise ValueError("Batch dependence")
            with torch.inference_mode():diag=predictor.model(public,return_diagnostics=True)["diagnostics"]
            for token,flag in diag.get("mass_identifiable",{}).items():
                field=direct["completion"]["load_groups"][token]["mass_kg"]
                if not flag and (field["completed_value"] is not None or field["status"]!="unresolved"):
                    raise ValueError("Prior-dependent mass reported as recovered")
            results.append({"profile":profile,"batch_max_abs":difference,"queries":len(direct["query"]),
               "mass_rank":diag.get("paired_profiled_mass_rank"),"mass_nullity":diag.get("paired_mass_nullity"),
               "public_mass_status":[f["mass_kg"]["status"] for f in direct["completion"]["load_groups"].values()]})
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()

