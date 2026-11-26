"""Matched real-scene MLP and Gaussian/ridge/small-physics baselines on the development split."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from env_check import environment
from real_data import BASE,BUDGETS,ROBOTS,SEEDS,frozen_manifest,metrics,read_records
from baselines import simple_predict
def run(out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    raw=read_records();m=frozen_manifest();torch.set_num_threads(2)
    (out/'config.json').write_text(json.dumps({'environment':environment(),'seeds':list(SEEDS),'budgets':list(BUDGETS),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'assumptions':'Train-on-location MLP uses periodic angles and scaled target coordinates, normalized only with support; 128 fixed full-batch AdamW epochs with learning rate .002 and two 48-unit layers. Ridge/GP fixed in statistical baseline implementation; physics UR5 reference differs from multirobot structural prior.'},indent=1)+'\n')
    for robot in ROBOTS:
        ids=m[robot]['partitions']['development']
        for n in BUDGETS:
            for seed in SEEDS:
                torch.manual_seed(seed);sup=m[robot]['support_order'][str(seed)][:n];keys=sup+ids
                q,p,y=(np.array([raw[robot][i][k] for i in keys]) for k in ('q','p','y'))
                preds=simple_predict(robot,q[:n],p[:n],y[:n],q[n:],p[n:])
                desc=np.c_[np.sin(np.deg2rad(q)),np.cos(np.deg2rad(q)),p/(1000 if robot=='UR5' else 3000)]
                x=torch.from_numpy(((desc-desc[:n].mean(0))/np.maximum(desc[:n].std(0),.1)).astype('float32'))
                mu=y[:n].mean(0); scale=y[:n].std(0).clip(.05)
                target=torch.from_numpy(((y[:n]-mu)/scale).astype('float32'))
                net=nn.Sequential(nn.Linear(x.shape[1],48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,3));opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
                train_log=[]
                for epoch in range(128):
                    loss=nn.functional.mse_loss(net(x[:n]),target);opt.zero_grad();loss.backward();opt.step();train_log.append(float(loss.detach()))
                with torch.no_grad():preds['site_mlp']=net(x[n:]).numpy()*scale+mu
                for name,yp in preds.items():
                    loc=out/name;loc.mkdir(exist_ok=True)
                    np.savez_compressed(loc/f'{robot}_n{n}_s{seed}.npz',ids=np.array(ids),truth=y[n:],pred=yp)
                    with (loc/'metrics.jsonl').open('a') as f:print(json.dumps({'robot':robot,'budget':n,'seed':seed,'metrics':metrics(y[n:],yp)}),file=f)
                modeldir=out/'site_mlp'/f'{robot}_n{n}_s{seed}';modeldir.mkdir()
                torch.save(net.state_dict(),modeldir/'weights.pt')
                (modeldir/'train.json').write_text(json.dumps({'seed':seed,'support_ids':sup,'loss_by_epoch':train_log,'target_mean':mu.tolist(),'target_std':scale.tolist()})+'\n')
    (out/'finished.json').write_text(json.dumps({'complete':True,'split':'development'})+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
