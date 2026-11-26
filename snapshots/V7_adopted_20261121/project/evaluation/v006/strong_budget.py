"""Nested, development-only support budget curves for the strongest fixed physical prior."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import torch
from real_data import BASE,ROBOTS,SEEDS,frozen_manifest,metrics,read_records,task_input
from env_check import environment

def nested_support_rows(manifest,seed):
    pool=manifest['partitions']['pool'];g=manifest['group_id']
    grouped={}
    for item in pool:grouped.setdefault(g[item],[]).append(item)
    keys=sorted(grouped);rng=np.random.default_rng(seed)
    clusters=[rng.permutation(grouped[keys[i]]).tolist() for i in rng.permutation(len(keys))]
    result=[group[j] for j in range(max(map(len,clusters))) for group in clusters if j<len(group)]
    if result[:64]!=manifest['support_order'][str(seed)]:raise RuntimeError('Mismatch with preregistered 64-record support prefix')
    return result

def execute(dest):
    sys.path.insert(0,str(BASE.parent/'v005'))
    from robust_connection import RobustConnectionPrior
    dest.mkdir(parents=True)
    net=RobustConnectionPrior();net.eval();torch.set_num_threads(2)
    m=frozen_manifest();data=read_records();rows=[];curve={}
    curve['runtime']=environment();curve['note']='Half/three-quarter/full ceilings evaluated separately for primary 64 records and the historical real support-pool size. Development only. Five seeds at 100% use the same complete record set.'
    curve['source_sha256']=hashlib.sha256((BASE.parent/'v005'/'robust_connection.py').read_bytes()).hexdigest();curve['split_sha256']=hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest();curve['robots']={}
    for r in ROBOTS:
        ms=m[r];obs=data[r];dev=ms['partitions']['development'];y=np.stack([obs[i]['y'] for i in dev])
        size=len(ms['partitions']['pool']);fixed={str(frac):int(np.ceil(64*frac)) for frac in (.5,.75,1)}
        entire={str(frac):int(np.ceil(size*frac)) for frac in (.5,.75,1)}
        allowed=sorted(set(fixed.values())|set(entire.values()))
        for s in SEEDS:
            order=nested_support_rows(ms,s)
            for n in allowed:
                sup=order[:n];u=task_input(r,sup,dev,obs)
                with torch.no_grad():pred=net(u)['residual_mm'][n:].numpy()
                row={'robot':r,'budget':n,'seed':s,'support_groups':len(set(ms['group_id'][i] for i in sup)),'metrics':metrics(y,pred)}
                rows.append(row)
                np.savez_compressed(dest/f'{r}_n{n}_s{s}.npz',ids=np.array(dev),pred=pred,truth=y,support=np.array(sup))
        curve['robots'][r]={'pool_records':size,'primary_64_fractions':fixed,'pool_fractions':entire,'macro_mae_by_budget':{str(n):np.mean([z['metrics']['macro_mae'] for z in rows if z['robot']==r and z['budget']==n]) for n in allowed}}
    curve['seed_level']=rows;(dest/'summary.json').write_text(json.dumps(curve,indent=1)+'\n')
    print(json.dumps(curve['robots'],indent=1))
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(); cli.add_argument('--output',type=Path,default=BASE/'runs'/'physical_budget_curve'); a=cli.parse_args();execute(a.output)
