"""Load the pinned end-to-end parent and score only publicly conditioned outputs."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import torch

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parents[1]
FC=ROOT/"experiments/full_coverage_v2"
PARENT=FC/"runs/coverage_rebase_std17/epoch_2.pt"
SOURCE_ORDER=("installation","joint","payload","unknown")
sys.path[:0]=[str(HERE/"runtime"),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from model import SceneModel

def digest(path):return sha256(Path(path).read_bytes()).hexdigest()

def load_parent(seed=109):
    torch.manual_seed(seed);torch.set_num_threads(1)
    if digest(PARENT)!="e62258bbccfd189517e6b95e061680de7f796e6a9996f7050db38421b58d2655":raise ValueError("Pinned parent changed")
    ck=torch.load(PARENT,weights_only=True,map_location="cpu")
    model=SceneModel(**ck["model_kwargs"]);inc=model.load_state_dict(ck["state_dict"],strict=False)
    assert not inc.unexpected_keys and all(n.startswith("allocation.") for n in inc.missing_keys)
    model.requires_grad_(False);model.allocation.requires_grad_(True)
    return model.eval(),ck["model_kwargs"]

def truth(task):
    return torch.tensor([[r["contributions"][name]["position_mean_mm"]+r["contributions"][name]["orientation_rotvec_deg"] for name in SOURCE_ORDER] for r in task["targets"]["query"]],dtype=torch.float32)

@torch.no_grad()
def freeze_episode(net,task):
    u=task["inputs"];out=net.base_prediction(u)
    parts=out["parts"];features,mobile,vectors=net.encode_refinement(u,parts)
    return (parts,features,mobile,vectors,truth(task),float(u["scene"]["robot_nominal"]["reach_reference_mm"]))

def source_forward(net,ep):
    return net.allocation.apply_cached(*ep[:4])

def save_checkpoint(net,kw,path):
    torch.save(dict(model_kwargs=kw,state_dict=net.state_dict()),path)

def atomic(path,value):
    import os
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
