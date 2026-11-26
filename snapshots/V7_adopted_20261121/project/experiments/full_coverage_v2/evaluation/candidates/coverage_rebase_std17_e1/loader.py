"""Load an immutable SceneModel snapshot with its registered constructor arguments."""
from pathlib import Path
import torch
from inference.predict import load_model_class

def load(model_dir:Path,checkpoint:Path):
    obj=torch.load(checkpoint,map_location='cpu',weights_only=True)
    net=load_model_class(model_dir)(**obj.get('model_kwargs',{}))
    net.load_state_dict(obj.get('state_dict',obj),strict=True)
    return net.eval()
