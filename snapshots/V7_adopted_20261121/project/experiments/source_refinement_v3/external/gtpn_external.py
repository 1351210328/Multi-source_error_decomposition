"""Registered 64-support GTPN reimplementation, same source architecture and support-only normalization."""
import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from kr300 import HERE,calc,data,sha
from protocol import SEEDS,query_ids,pair_ids
from score_external import check_lock,read,atomic
from gtpn_arch import GTPN

def inputs(q):
    steps=[np.zeros(6)]+[np.eye(6)[i]*np.deg2rad(k) for i in range(6) for k in (-2.,-1.,1.,2.)]
    grid=q[:,None,:]+np.asarray(steps)[None,:,:]
    # Published robot-specific perturbation features; no guessed joint-limit clipping.
    _,tcp=calc(grid.reshape(-1,6));pos=tcp[:,:3,3].reshape(len(q),25,3)/1000
    return torch.tensor(q,dtype=torch.float32),torch.tensor(pos,dtype=torch.float32)
def fit(arg):
    key,technical=arg
    import time
    if not technical:check_lock()
    torch.set_num_threads(1)
    d=data();it=read(HERE/"tasks.json")[key];s=np.array(it["support_ids"]);w=it["workspace"]
    q=query_ids(d,w,it["mode"]) if not technical else np.flatnonzero((d["ws"]==w)&(d["roles"]=="technical"))
    dest=HERE/("technical_gtpn" if technical else "gtpn64")/key;dest.mkdir(exist_ok=True,parents=True)
    if (dest/"finished.json").exists():
        assert read(dest/"finished.json")["pred_sha256"]==sha(dest/"pred.npz");return key
    y=d["observed"][s]-d["nominal"][s];mu=y.mean(0);std=y.std(0).clip(.05)
    target=torch.tensor((y-mu)/std,dtype=torch.float32);x,geom=inputs(d["q"][s]);xx,gg=inputs(d["q"][q]);seed=it["seed"]
    torch.manual_seed(seed);net=GTPN();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    epochs=2 if technical else 300;schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    loss_trace=[]
    for epoch in range(epochs):
        net.train();total=0.
        for batch in torch.randperm(len(s)).split(32):
            opt.zero_grad();pred=net(x[batch],geom[batch]);loss=nn.functional.mse_loss(pred,target[batch]);loss.backward();opt.step();total+=float(loss.detach())*len(batch)
        schedule.step();loss_trace.append(total/len(s))
    net.eval()
    with torch.inference_mode():
        pred=torch.cat([net(xx[i:i+64],gg[i:i+64]) for i in range(0,len(q),64)]).double().numpy()*std+mu
    truth=d["observed"][q]-d["nominal"][q];err=pred-truth;lookup={v:i for i,v in enumerate(q)}
    pr={}
    for mass,pairs in pair_ids(d,q).items():
        l,r=np.array([[lookup[a],lookup[b]] for a,b in pairs]).T
        pr[str(mass)]=float(np.sqrt(np.square(err[r]-err[l]).sum(1).mean()))
    np.savez_compressed(dest/"pred.npz",pred=pred,ids=q,support=s)
    torch.save({"state_dict":net.state_dict(),"seed":seed,"mu":mu.tolist(),"std":std.tolist()},dest/"state.pt")
    atomic(dest/"finished.json",{"key":key,"epochs":epochs,"n":len(q),"mae_xyz_mean_mm":float(np.abs(err).mean()),
          "vector_rmse_mm":float(np.sqrt(np.square(err).sum(1).mean())),"paired_response_RMSE_mm":pr,"weights_sha256":sha(dest/"state.pt"),
          "training_mse_trace":loss_trace,"pred_sha256":sha(dest/"pred.npz")});return key
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["technical","formal"]);p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();tech=a.mode=="technical"
    if not tech:check_lock()
    keys=[f"w{w}_local_known_n64_s{s}" for w in (1,2) for s in SEEDS] if not tech else ["w1_local_known_n64_s17"]
    with ProcessPoolExecutor(a.workers) as pool:
        for k in pool.map(fit,[(k,tech) for k in keys]):print("GTPN",k,flush=True)
    if not tech:
        root=HERE/"gtpn64";atomic(root/"complete.json",{k:sha(root/k/"finished.json") for k in keys})
if __name__=="__main__":main()

