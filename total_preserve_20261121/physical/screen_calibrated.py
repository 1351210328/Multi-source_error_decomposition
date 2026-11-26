"""Development-only selection; all return values are frozen total-position corrections."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,argparse
import numpy as np
import torch
from .calibrated import predict,applicable,NAMES
from .dev_real import task
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict as forward
from rebuild_v7_20261121.training.bridge import subsets,episode,stable,BUDGETS
H=Path(__file__).resolve().parent;STEPS=(.125,.25,.5,.75,1.)
def init():
    global net
    torch.set_num_threads(1);net=released()

@torch.no_grad()
def real_case(key):
    arm,n,seed=key;p,y=task(arm,n,seed);b=forward(net,p);err=b['total'][:,:3].numpy()-y
    out={'base':np.abs(err).mean().item()}
    for k,d in predict(p,b).items():
        for t in STEPS:out[f'{k}_{t}']=np.abs(err+d.numpy()*t).mean().item()
    return dict(arm=arm,budget=n,seed=seed,eligible=bool(applicable(p['support'])),metrics=out)

def grouped(r):
    return [[r['arm'],r['budget'],r['seed'],r['eligible'],r['metrics']]]

@torch.no_grad()
def simulated(rec):
    sid=rec['scene_id'];v=data.load(rec);profile=data.profile(rec); counters={};scores={}
    for b in BUDGETS:
        for s,q in subsets(v,b,stable(sid,'evaluation')):
            use={'q':v['geom']['q'][v['pose'][s]]}
            if not applicable(use):continue
            counters[b]=counters.get(b,0)+1
            pub,truth=episode(v,s,q,profile,stable(sid,'evalmask'));base=forward(net,pub)
            e0=(base['parts'][:,3,:3]-truth[:,3,:3]).numpy();et=(base['total'][:,:3]-truth[:,:,:3].sum(1)).numpy()
            for k,d in predict(pub,base).items():
                d=d.numpy()
                for t in STEPS:
                    diff=t*d;a=e0+diff;f=et+diff
                    item=np.array([(np.abs(a)<=.158004).sum()-(np.abs(e0)<=.158004).sum(),(a*a-e0*e0).sum(),(f*f-et*et).sum(),len(a)])
                    name=f'{k}_{t}'
                    if name not in scores:scores[name]=np.zeros(4)
                    scores[name]+=item
    return dict(scene=sid,profile=profile,eligible=counters,scores={k:v.tolist() for k,v in scores.items()})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--workers',type=int,default=15);args=ap.parse_args()
    if args.mode=='real':
        inputs=[(a,n,s) for a in ('UR5','R2700','R3100','R3330') for n in (8,16,32,64) for s in (17,29,41,53,67)];one=real_case
    else:inputs=data.split('development');one=simulated
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        rows=list(pool.map(one,inputs))
    (H/(args.mode+'_calibrated_dev.json')).write_text(json.dumps(rows))
    if args.mode=='real':
        for arm in ('UR5','R2700','R3100','R3330'):
            runs=[r for r in rows if r['arm']==arm and r['budget']==64]
            means={k:np.mean([r['metrics'][k] for r in runs]) for k in runs[0]['metrics']}
            print(arm,'baseline',round(means['base'],5),'eligible',sum(r['eligible'] for r in runs),'top',[(k,round(v,5)) for k,v in sorted(means.items(),key=lambda x:x[1])[:5]],'crossfit',round(means['tcp_fit_1.0'],5),flush=True)
    else:
        import collections
        tot=collections.defaultdict(lambda:np.zeros(4)); by=collections.Counter()
        for r in rows:
            by.update({int(k):v for k,v in r['eligible'].items()})
            for k,z in r['scores'].items():tot[k]+=z
        print('eligible folds by support',by,'candidate risk change',dict(tot),flush=True)
if __name__=='__main__':main()

