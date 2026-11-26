"""Locked real replay: one predictor selected before the test, identical support/query IDs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import json,csv
import numpy as np
import torch
from . import release
from ..root_tasks import task,mae
from rebuild_v7_20261121.training.model import predict
from rebuild_v7_20261121.training.public_api import released
H=Path(__file__).resolve().parent
def init():
    global net
    torch.set_num_threads(1);net=released()
def one(key):
    arm,b,seed=key
    p,y,g=task(arm,'test',b,seed)
    with torch.inference_mode():
        old=predict(net,p);new,d=release.apply(net,p,old)
    path=H/'real'/f'{arm}_n{b}_s{seed}.npz'
    np.savez_compressed(path,total=new['total'].numpy(),correction=d.numpy(),true_xyz=y)
    return dict(arm=arm,b=b,seed=seed,n=len(y),active=bool(torch.any(d)),old=mae(old['total'][:,:3].numpy(),y,g),candidate=mae(new['total'][:,:3].numpy(),y,g))
if __name__=='__main__':
    (H/'real').mkdir(exist_ok=True)
    keys=[(arm,b,s) for arm in ('UR5','R2700','R3100','R3330','KR300-1','KR300-2') for b in (8,16,32,64) for s in (17,29,41,53,67)]
    with ProcessPoolExecutor(12,initializer=init) as pool:res=list(pool.map(one,keys))
    (H/'real_cases.json').write_text(json.dumps(res,indent=2)+'\n')
    grouped=defaultdict(list)
    for r in res:grouped[r['arm'],r['b']].append(r)
    with (H/'real_scores.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['arm','budget','baseline_mm','reference_mm','changed_support_draws'])
        for (a,b),v in grouped.items():wr.writerow([a,b,np.mean([x['old'] for x in v]),np.mean([x['candidate'] for x in v]),sum(x['active'] for x in v)])

