"""Batch independence and safe reuse of the support-only risk estimate."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import torch
from model import SceneModel


def run(public, checkpoint):
    net=SceneModel().eval()
    bundle=torch.load(checkpoint,map_location="cpu",weights_only=True)
    net.load_state_dict(bundle.get("state_dict",bundle))
    a=deepcopy(public);a["query"]=a["query"][:1]
    b=deepcopy(a);extra=deepcopy(a["query"][0])
    extra["load_group"]="unrelated_known_load"
    b["query"].append(extra)
    b["load_groups"][extra["load_group"]]={"mass_kg":{"value":2.,"observed_mask":1},
                                            "com_flange_mm":{"value":[0.,0.,60.],"observed_mask":1}}
    with torch.inference_mode():
        cache=net.condition(a);one=net(a,support_cache=cache)
        uncached=net(b,return_diagnostics=True)
        batch=net(b,support_cache=cache)
        probe=deepcopy(a);probe["support"][0]["total_position_error_mm"][0]+=.2
        rejected=False
        try:net(probe,support_cache=cache)
        except ValueError:rejected=True
    delta=(batch["parts"][0]-one["parts"][0]).abs().max().item()
    delta_cache=(uncached["parts"]-batch["parts"]).abs().max().item()
    assert delta<2e-5 and delta_cache<2e-5 and rejected
    return {"batch_independence_max_abs":delta,"cached_vs_fresh_max_abs":delta_cache,
            "changed_support_rejected":rejected,"direct_weights_for_hidden_and_observed_load":uncached["diagnostics"]["direct_weight_per_query"]}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True,type=Path);p.add_argument("--checkpoint",required=True,type=Path)
    a=p.parse_args();torch.set_num_threads(2);print(json.dumps(run(json.loads(a.input.read_bytes()),a.checkpoint),indent=2))
