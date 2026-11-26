"""Immutable train/dev physical-source comparison features; every scheduled installation is exhaustive."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.fixed_tolerance_v5.model.extract import atomic,digest,specs
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world
from inference.predict import load_model_class
V5=ROOT/'experiments/fixed_tolerance_v5/model/constrained/best.pt'
def init():
    global NET
    torch.set_num_threads(1)
    ck=torch.load(V5,map_location='cpu',weights_only=True);NET=load_model_class(HERE/'code')(**ck['model_kwargs'])
    r=NET.load_state_dict(ck['state_dict'],strict=False)
    if r.missing_keys!=['mechanical_gains'] or r.unexpected_keys:raise ValueError(r)
    NET.eval()
def one(row):
    role,sid,n,pr,layout=row
    dst=HERE/'cache'/role/(sid+f'_{n}.npz')
    if dst.is_file():return
    sc=open_world(sid,expected_split=role);data={k:[] for k in ('err','bank','band','id')}
    with torch.inference_mode():
        for ep in episodes(sc,n,19361 if role=='train' else 21573,profile=pr,layout=layout):
            cache=NET.condition(ep.context()['inputs'])
            for k in range(0,len(ep.query_rows),512):
                ids=ep.query_rows[k:k+512];pub=ep.task(ids)['inputs'];targets=ep.numeric(ids)[1]
                o,v,band=NET.physical_trial(pub,cache)
                err=o['parts'][:,:,:3].double().numpy()-targets['source_position_mean_mm']
                for key,val in zip(data,(err.astype('float32'),v.numpy(),np.full(len(ids),band,dtype='int8'),ids)):
                    if not np.isfinite(val).all():raise ValueError('Nonfinite '+key)
                    data[key].append(val)
    data={k:np.concatenate(v) for k,v in data.items()}
    if not np.array_equal(np.sort(data['id']),np.arange(sc.n_rows)):raise ValueError('Incomplete rows')
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez(tmp,**data,scene=sid,model=sc.model,support=n,profile=pr,layout=layout);tmp.replace(dst)
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--smoke',action='store_true');cli.add_argument('--workers',type=int,default=40);a=cli.parse_args()
    allrows=list(specs('train'))+list(specs('development'));import hashlib
    allrows.sort(key=lambda row:hashlib.sha256(str(row).encode()).digest())
    if a.smoke:
        init();one(next(t for t in allrows if t[3]=='scene_hidden'));print('Smoke passed',flush=True);return
    doc={'model_sources':{p.name:digest(p) for p in (HERE/'code').glob('*.py')},'program':digest(__file__),'parent':digest(V5),'roles':['train','development'],
         'train_scenes':3013,'development_scenes':433,'training_one_assigned_setting_per_installation':True,'development_six_budgets_each':True,'public_solver':'linearized constrained inverse mechanical states, public optional observations fixed, original total and angular predictions fixed','design':digest(HERE/'design.json')}
    pf=HERE/'coverage_protocol.json'
    if pf.exists() and json.loads(pf.read_bytes())!=doc:raise RuntimeError('Protocol differs')
    atomic(pf,doc)
    with ProcessPoolExecutor(a.workers,initializer=init,mp_context=mp.get_context('fork')) as pool:
        for j,_ in enumerate(pool.map(one,allrows),1):
            if j%200==0:print(j,len(allrows),flush=True)
    atomic(HERE/'coverage_complete.json',{'settings':len(allrows),'protocol':digest(pf)})
if __name__=='__main__':main()
