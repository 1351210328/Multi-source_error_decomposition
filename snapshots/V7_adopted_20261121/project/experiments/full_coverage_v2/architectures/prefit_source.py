"""Train only the two damping hyperparameters on fixed TRAIN installations, without accessing development scores."""
from pathlib import Path
from hashlib import sha256
import json,sys,time
import torch
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]; SRC=HERE/"source_posterior"
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments/v001")]
from inference.predict import load_model_class
from fast_scene import load_scene
from losses import objective


def main():
    torch.set_num_threads(1);torch.manual_seed(175)
    plan=json.loads((SRC/"DEVELOPMENT_PLAN.json").read_bytes())
    c=torch.load(ROOT/plan["reference_initialization"],weights_only=True)
    net=load_model_class(SRC)(**c["model_kwargs"])
    inc=net.load_state_dict(c["state_dict"],strict=False)
    assert all(k.startswith(("adaptation.","local.","block_prior.","nested_gate.")) for k in inc.missing_keys) and not inc.unexpected_keys
    for name,p in net.named_parameters():p.requires_grad_(name.startswith("adaptation."))
    trainable=[p for p in net.parameters() if p.requires_grad]
    assert len(trainable)==2
    opt=torch.optim.Adam(trainable,lr=.02)
    initial=dict((k,float(p)) for k,p in net.named_parameters() if k.startswith("adaptation."))
    logs=[]
    for i,sid in enumerate(plan["prefit_training_only"]):
        frame=plan["frames"][i%2];profile=("mixed","load_hidden","scene_hidden")[i%3]
        s=load_scene(sid,frame,root=Path(plan["physical_root"]))
        task=s.sample_task(n_support=32,n_query=32,seed=701+i,profile=profile,support_poses=16)
        opt.zero_grad(set_to_none=True)
        pred=net(task["inputs"],return_diagnostics=True);cost=objective(task,pred)
        assert torch.isfinite(cost)
        diag=pred["diagnostics"]["source_covariance"]
        active=any(p.requires_grad for p in [cost])
        gradients={}
        if active:
            cost.backward()
            for name,p in net.named_parameters():
                if p.requires_grad and p.grad is not None:
                    assert torch.isfinite(p.grad).all()
                    gradients[name]=float(p.grad.norm())
            torch.nn.utils.clip_grad_norm_(trainable,1.)
            opt.step()
        logs.append(dict(scene=sid,frame=frame,profile=profile,loss=float(cost.detach()),active=active,
                         reasons=diag["reason"],grad=gradients))
    out={k:v.detach().cpu() for k,v in net.state_dict().items() if k.startswith("adaptation.")}
    target=SRC/"prefit_adaptation.pt";torch.save(out,target)
    (SRC/"prefit.json").write_text(json.dumps(dict(initial=initial,final={k:float(v) for k,v in out.items()},
          train_only=True,nonzero_gradient_cases=sum(any(x>0 for x in r["grad"].values()) for r in logs),
          prior_source_sha256=sha256((SRC/"source_contrast.py").read_bytes()).hexdigest(),
          checkpoint_sha256=sha256(target.read_bytes()).hexdigest(),losses=logs,python=sys.executable),indent=1)+"\n")
    print(initial,{k:float(v) for k,v in out.items()},len(logs),flush=True)

if __name__=="__main__":main()

