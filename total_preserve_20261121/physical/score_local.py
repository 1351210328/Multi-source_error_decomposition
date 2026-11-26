"""Log raw additive axis-wise statistics on held-out poses in a single local neighborhood."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from rebuild_v7_20261121.training.bridge import episode,stable
from . import advanced,candidate
from .local_protocol import installs,sample_episodes
H=Path(__file__).resolve().parent

def init():
    global net
    torch.set_num_threads(1);net=released()

def metrics(yp,yt,om):
    e=yp-yt;v=(yp.sum(1)-om)
    src=np.stack([(np.abs(e)<=.158004).sum(0),np.abs(e).sum(0),(e*e).sum(0)],-1)
    obs=np.stack([np.abs(v).sum(0),(v*v).sum(0)],-1)
    return src,obs

@torch.no_grad()
def one(r):
    sc=data.load(r);sid=r['scene_id'];result=[]
    for b,s,q in sample_episodes(sc,sid):
        for profile in ('position_only','mixed'):
            p,y=episode(sc,s,q,profile,stable(sid,'local_mask_v1'))
            y=y.numpy()[:,:,:3];obs=sc['observation'][q,:3]
            base=predict(net,p);parts=base['parts'].numpy()[:,:,:3];m0,o0=metrics(parts,y,obs)
            simple=candidate.predict(p,base);ro=advanced.predict(p,base)
            ds={'crossfit':simple['crossfit'],'smooth_wide':.5*simple['smooth_wide'],'robust_mini':ro['rigid_mini'],'robust_adaptive':ro['adaptive'],'robust_distributed':.75*ro['distributed']}
            if hasattr(one,'extra'):ds.update(one.extra(p,base))
            info={'base':{'source':m0.tolist(),'observed':o0.tolist()}}
            for k,z in ds.items():
                lab=parts.copy();lab[:,3]+=z.numpy()
                m,o=metrics(lab,y,obs);info[k]={'source':m.tolist(),'observed':o.tolist()}
            result.append(dict(scene=sid,arm=r['model'],profile=profile,budget=b,support_poses=len(np.unique(sc['pose'][s])),query=len(q),eligible=bool(candidate.applicable(p['support'])),stats=info))
    return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument('role',choices=['development','calibration','heldout_model']);ap.add_argument('--workers',type=int,default=12)
    args=ap.parse_args()
    if args.role!='development':raise RuntimeError('Production candidate must be frozen before independent evaluation; use its own verification wrapper.')
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        rows=[v for rs in pool.map(one,installs(args.role)) for v in rs]
    (H/'local_development.json').write_text(json.dumps(rows))
    for mode in ('position_only','mixed'):
        cases=[a for a in rows if a['profile']==mode];n=sum(r['query'] for r in cases)
        for key in cases[0]['stats']:
            sm=np.sum([c['stats'][key]['source'] for c in cases],0)
            obs=np.sum([c['stats'][key]['observed'] for c in cases],0)
            print(mode,key,'tasks',len(cases),'q',n,'unknown_hit,rmse',sm[3,:,0].sum()/(3*n),np.sqrt(sm[3,:,2].sum()/n),'total_mae,rmse',obs[:,0].sum()/(3*n),np.sqrt(obs[:,1].sum()/n),flush=True)
if __name__=='__main__':main()

