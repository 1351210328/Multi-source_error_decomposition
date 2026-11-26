"""Measure learned parameter changes relative to each run's actual model initialization."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from common import STAGE,digest,model_class,read,write

def inspect(tag):
    name,k=tag.rsplit("_e",1);run=STAGE/"runs"/name
    a=read(run/"config.json")["arguments"]
    torch.set_num_threads(1);torch.manual_seed(a["seed"])
    parent=torch.load(run/"parent.pt",weights_only=True,map_location="cpu")
    options={**parent["model_kwargs"],**a["model_options"]}
    net=model_class(run/"code")(**options)
    inc=net.load_state_dict(parent["state_dict"],strict=False);assert not inc.unexpected_keys
    initial=dict(net.named_parameters())
    path=run/f"epoch_{int(k)}.pt";h=digest(path)
    if h!=read(run/f"epoch_{int(k)}.json")["weights_sha256"]:raise ValueError("Unexpected state")
    state=torch.load(path,weights_only=True,map_location="cpu")["state_dict"]
    groups=defaultdict(list);new={};all_max=0.
    for key,ten in initial.items():
        orig=ten.detach().double();final=state[key].detach().double()
        delta=final-orig
        dct={"elements":delta.numel(),"l2":float(delta.norm()),"max_abs":float(delta.abs().max()),"changed_elements":int(torch.count_nonzero(delta))}
        if key in inc.missing_keys:new[key]=dct
        groups[key.split(".")[0]].append(dct);all_max=max(all_max,dct["max_abs"])
    sums={k:{"elements":sum(d["elements"] for d in ds),"changed":sum(d["changed_elements"] for d in ds),
             "l2":float(np.sqrt(sum(d["l2"]**2 for d in ds)))} for k,ds in groups.items()}
    assert all_max>0 and sums["direct"]["changed"]==0
    result={"candidate":tag,"weights_sha256":h,"parent_sha256":digest(run/"parent.pt"),"all_parameters_by_module":sums,
            "new_parameters":new,"new_parameters_changed":sum(x["changed_elements"] for x in new.values()),
            "scope":"difference after optimization relative to the same source, parent weights, constructor options and torch initialization seed"}
    write(STAGE/"parameter_updates"/(tag+".json"),result);return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("candidate")
    a=p.parse_args();r=inspect(a.candidate);print(r["candidate"],r["new_parameters_changed"])

