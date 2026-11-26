"""Freeze public support-conditioned features and labels; training and development only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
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
V4=ROOT/'experiments/world_sources_v4/model'
from inference.predict import load_model_class
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,BUDGETS
from experiments.world_sources_v4.model.collect import schedule
OLD=V4/'best.pt'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,d):
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
def init():
    global model
    torch.set_num_threads(1)
    ck=torch.load(OLD,weights_only=True,map_location='cpu')
    if digest(OLD)!='2542e64361c7e7642ca4036b9669e329fc5c6388acd2844a83a1e2eb072ebcb5':raise ValueError('v4 hash mismatch')
    model=load_model_class(HERE/'code')(**ck['model_kwargs'])
    inc=model.load_state_dict(ck['state_dict'],strict=False)
    if inc.unexpected_keys or any(k!='fixed_mode' and not k.startswith('fixed_head.') for k in inc.missing_keys):raise ValueError(inc)
    model.eval()
def specs(role):
    for role,sid,b,profile,layout in schedule(role):
        for budget in (BUDGETS if role=='development' else [b]):
            yield role,sid,budget,profile,layout
def process(spec):
    role,sid,b,profile,layout=spec
    dst=HERE/'cache'/role/(sid+f'_{b}.npz')
    if dst.is_file():return
    sc=open_world(sid,expected_split=role);seed=21573 if role=='development' else 19361
    data={k:[] for k in ('err','delta4','bank','ctx','total','row')}
    with torch.inference_mode():
        for ep in episodes(sc,b,seed,profile=profile,layout=layout):
            cache=model.condition(ep.context()['inputs'])
            for start in range(0,len(ep.query_rows),512):
                ids=ep.query_rows[start:start+512];pub=ep.task(ids)['inputs'];y=ep.numeric(ids)[1]
                out,v4,bank,ctx=model.features(pub,cache)
                target=np.concatenate((y['source_position_mean_mm'],y['source_orientation_rotvec_deg']),axis=-1)
                total=np.concatenate((y['total_position_mean_mm'],y['total_orientation_rotvec_deg']),axis=-1)
                err=out['parts'].double().numpy()-target
                totalerr=out['total'].double().numpy()-total
                if np.abs(err.sum(1)-totalerr).max()>3e-5:raise ArithmeticError('Additivity')
                for k,v in zip(data,(err,v4.numpy(),bank.numpy(),ctx.numpy(),totalerr,ids)):
                    if not np.isfinite(v).all():raise ArithmeticError(k)
                    data[k].append(v.astype(np.int32 if k=='row' else np.float32))
    block={k:np.concatenate(v) for k,v in data.items()}
    if not np.array_equal(np.sort(block['row']),np.arange(sc.n_rows)):raise ValueError('Missing rows')
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez(tmp,**block,scene=sid,robot=sc.model,budget=b,profile=profile,layout=layout);tmp.replace(dst)
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--workers',type=int,default=36);cli.add_argument('--smoke',action='store_true');a=cli.parse_args()
    rows=list(specs('train'))+list(specs('development'))
    rows.sort(key=lambda x:hashlib.sha256(str(x).encode()).digest())
    src={p.name:digest(p) for p in (HERE/'code').glob('*.py')}
    doc={'feature_code':src,'collector':digest(__file__),'parent':digest(OLD),'train':3013,'development':433,'development_settings':433*6,'training_settings':3013,
        'seed_by_split':[19361,21573],'data':'two complementary world pose folds, every physical row once for every scheduled episode pair; one prespecified budget per train installation and all six per development installation; public missing fields passed by mask','semantics':'component conditional means and total conditional means in world coordinates'}
    pf=HERE/'feature_protocol.json'
    if pf.exists() and json.loads(pf.read_bytes())!=doc:raise RuntimeError('Feature code changed')
    if not pf.exists():atomic(pf,doc)
    if a.smoke:
        init();process(rows[0]);print(rows[0]);return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,mp_context=mp.get_context('fork')) as pool:
        for i,_ in enumerate(pool.map(process,rows),1):
            if i%200==0:print(i,len(rows),flush=True)
    atomic(HERE/'features_complete.json',{'entries':len(rows),'protocol':digest(pf)})
if __name__=='__main__':main()
