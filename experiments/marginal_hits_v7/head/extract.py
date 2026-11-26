"""Store only public hypothesis descriptors and training/evaluation target residuals in separate arrays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from experiments.fixed_tolerance_v5.model.extract import atomic,digest,specs
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes
from inference.predict import load_model_class
BASE=ROOT/'experiments/source_identification_v6/mechanics/load_gate/best.pt'
def init():
    global NET
    torch.set_num_threads(1);ck=torch.load(BASE,weights_only=True,map_location='cpu')
    if digest(BASE)!='6bdeec1868e8710ba083f18b0f9c264b515caf4452448f8415fde18cef5aea0c':raise ValueError('Wrong incumbent')
    NET=load_model_class(HERE/'code')(**ck['model_kwargs']);missing=NET.load_state_dict(ck['state_dict'],strict=False)
    if missing.unexpected_keys or any(not(k.startswith('interval_head.') or k in ('minimum_expected_gain','enabled_interval')) for k in missing.missing_keys):raise RuntimeError(missing)
    NET.eval()
def one(spec):
    role,sid,b,profile,layout=spec;dst=HERE/'cache'/role/(sid+f'_{b}.npz')
    if dst.exists():return
    sc=open_world(sid,expected_split=role);seen=np.zeros(sc.n_rows,dtype=np.uint8);data={k:[] for k in ('x','base','hint','mask','target')}
    with torch.inference_mode():
        for ep in episodes(sc,b,19361 if role=='train' else 21573,profile=profile,layout=layout):
            cache=NET.condition(ep.context()['inputs'])
            for k in range(0,len(ep.query_rows),512):
                ids=ep.query_rows[k:k+512];pub=ep.task(ids)['inputs']
                o,x,base,hint,mask=NET.trial_inputs(pub,cache)
                y=ep.numeric(ids)[1]['source_position_mean_mm']-base.double().numpy()
                if np.abs(o['parts'].double().numpy().sum(1)-o['total'].double().numpy()).max()>5e-5:raise ArithmeticError('Frozen source closure')
                for name,val in zip(data,(x.numpy(),base.numpy(),hint.numpy(),mask.numpy(),y.astype('float32'))):
                    if not np.isfinite(val).all():raise ArithmeticError(name)
                    data[name].append(val)
                seen[ids]+=1
    if not (seen==1).all():raise ValueError('Missing query')
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez(tmp,**{k:np.concatenate(v) for k,v in data.items()},model=sc.model,scene=sid,profile=profile,layout=layout,budget=b)
    tmp.replace(dst)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=40);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    allrows=list(specs('train'))+list(specs('development'))
    allrows.sort(key=lambda x:hashlib.sha256(str(x).encode()).hexdigest())
    doc={'incumbent':digest(BASE),'code':{p.name:digest(p) for p in (HERE/'code').glob('*.py')},'extractor':digest(__file__),'training':3013,'development':433,'settings':5611,
         'sample_unit':'every original physical row exactly once per assigned training task or per one of six development budgets; two pose-disjoint complementary folds'}
    if a.smoke:
        init();one(allrows[0]);print(allrows[0]);return
    pf=HERE/'feature_protocol.json'
    if pf.exists() and json.loads(pf.read_bytes())!=doc:raise RuntimeError('Feature protocol changed')
    atomic(pf,doc)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,mp_context=mp.get_context('fork')) as ex:
        for i,_ in enumerate(ex.map(one,allrows),1):
            if i%200==0:print(i,len(allrows),flush=True)
    atomic(HERE/'coverage_complete.json',{'settings':len(allrows),'plan':digest(pf)})
if __name__=='__main__':main()
