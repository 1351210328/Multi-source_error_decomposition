"""Mechanism-focused source-covariance checks and official real-development identity."""
from pathlib import Path
from hashlib import sha256
import json,sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];SRC=HERE/"source_posterior"
sys.path[:0]=[str(SRC),str(ROOT),str(HERE.parent/"evaluation")]
from source_contrast import SourceContrast,support_strength
from inference.predict import load_model_class,json_value
from common import projected_records,ROBOTS,SEEDS,task_input,frozen_manifest,ordered_inputs


def small():
    torch.manual_seed(6);m=36
    hs=torch.zeros(m,18,dtype=torch.double)
    hs[:6,:6]=torch.eye(6)
    hs[6:12,6:12]=torch.eye(6)
    same=hs.clone();same[:,6:12]=2.5*same[:,:6]
    y=torch.randn(m,dtype=torch.double);noise=torch.full_like(y,.3)
    u=.35*torch.eye(m,dtype=torch.double)
    layer=SourceContrast().double()
    s,diag=layer(same,u,noise,y,1.,True)
    assert abs(float(s[0]-s[1]))<1e-10 and s[2].item()==1.
    collinear=same[:,:6]@same[:,:6].T
    ss,_=layer(same,collinear,noise,y,1.)
    torch.testing.assert_close(ss,torch.ones_like(ss),atol=1e-11,rtol=0.)
    y[:6]=.1;y[6:12]=4.
    scales,diag=layer(hs,u,noise,y,1.,True);tr=torch.tensor(diag["whitened_trace"],dtype=scales.dtype)
    assert abs(float((tr*scales).sum()-tr.sum()))<1e-9
    assert scales[1]>scales[0] and scales[2]==1.
    perm=torch.randperm(m)
    shuffled,_=layer(hs[perm],u[perm][:,perm],noise[perm],y[perm],1.)
    torch.testing.assert_close(scales,shuffled,atol=1e-11,rtol=0)
    scales[1].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad) and p.grad.abs()>0 for p in layer.parameters())
    return dict(identical_normalized_patterns=s.tolist(),unobservable_contrast=ss.tolist(),distinguishable=scales.tolist(),
                spectrum=diag["fisher_contrast_spectrum"],trace_difference=float((tr*scales).sum()-tr.sum()))


def real_check():
    plan=json.loads((SRC/"DEVELOPMENT_PLAN.json").read_bytes())
    b=torch.load(ROOT/plan["reference_initialization"],weights_only=True);models=[]
    for p in (HERE/"rebased_geometry",SRC):
        net=load_model_class(p)(**b["model_kwargs"]);net.load_state_dict(b["state_dict"],strict=False);models.append(net.eval())
    models[1].adaptation.load_state_dict({k.split(".",1)[1]:v for k,v in torch.load(SRC/"prefit_adaptation.pt",weights_only=True).items()})
    man=frozen_manifest();d=projected_records(man,"development");sites={}
    with torch.inference_mode():
        for robot in ROBOTS:
            ids=man[robot]["partitions"]["development"]
            truth=np.array([d[robot][j]["y"] for j in ids]);scores=[]
            for seed in SEEDS:
                pool=man[robot]["support_order"][str(seed)][:64]
                pub=ordered_inputs(task_input(robot,pool,ids,d[robot]))
                a,both=[z(pub,return_diagnostics=True) for z in models]
                assert both["diagnostics"]["source_covariance"]["informative_pose_count"]==0
                assert torch.equal(a["parts"].contiguous().view(torch.uint8),both["parts"].contiguous().view(torch.uint8))
                assert torch.equal(a["total"].contiguous().view(torch.uint8),both["total"].contiguous().view(torch.uint8))
                assert json_value(a["completion"])==json_value(both["completion"])
                scores.append(float(np.abs(both["total"][:,:3].numpy()-truth).mean()))
            sites[robot]=dict(macro_mae_mm=float(np.mean(scores)),seeds=scores,all_total_and_parts_byte_equal=True,
                              all_published_completions_identical=True)
    return sites


if __name__=="__main__":
    torch.set_num_threads(1)
    result={"algebra":small(),"real_development":real_check()}
    (SRC/"algebra_and_real.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)

