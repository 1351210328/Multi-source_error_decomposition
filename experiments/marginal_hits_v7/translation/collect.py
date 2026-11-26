import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,os,sys,hashlib
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from inference.predict import FrozenScenePredictor
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world,BUDGETS
from experiments.world_sources_v4.model.collect import schedule
from features import GRID,TOL,eligible,features,utility
CK=ROOT/'experiments/source_identification_v6/mechanics/load_gate/best.pt'
def init():
    global NET
    torch.set_num_threads(1)
    NET=FrozenScenePredictor(CK).model.eval()
def one(spec):
    role,sid,scheduled,profile,layout=spec
    dest=HERE/'cache'/role/(sid+'.npz')
    if dest.exists():return
    if profile not in ('position_only','mixed','scene_hidden'):return
    seed={'train':19361,'development':21573,'test':701199}[role]
    sc=open_world(sid,expected_split=role)
    budgets=BUDGETS if role!='train' else BUDGETS[BUDGETS.index(scheduled)%2::2]
    xs=[];curves=[];ns=[];bs=[];axes=[];folds=[];base=[]
    with torch.inference_mode():
        for b in budgets:
            for ep in episodes(sc,b,seed,profile=profile,layout=layout):
                pub=ep.context()['inputs'];selected=eligible(pub)
                if not selected.any():continue
                c=NET.condition(pub)
                x=features(NET,pub,c)
                err=[]
                for a in range(0,len(ep.query_rows),512):
                    ix=ep.query_rows[a:a+512];o=NET(ep.task(ix)['inputs'],support_cache=c)
                    t=ep.numeric(ix)[1]['source_position_mean_mm']
                    err.append(o['parts'][:,:,:3].double().numpy()-t)
                e=np.concatenate(err);v=utility(e)
                for axis in np.where(selected)[0]:
                    xs.append(x[axis]);curves.append(v[axis]);ns.append(len(e));bs.append(b);axes.append(axis);folds.append(ep.fold);base.append((np.abs(e[:,:,axis])<=TOL).sum(0))
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=np.asarray(xs,np.float32),v=np.asarray(curves,np.int32),n=ns,b=bs,axis=axes,fold=folds,base=base,profile=profile,layout=layout);tmp.replace(dest)
def main():
    a=argparse.ArgumentParser();a.add_argument('--role',choices=['train','development','test'],required=True);a.add_argument('--workers',type=int,default=20);a.add_argument('--smoke',action='store_true');args=a.parse_args()
    if args.role=='test' and not (HERE/'selection.json').is_file():raise RuntimeError('Lock before evaluation')
    (HERE/'cache'/args.role).mkdir(parents=True,exist_ok=True)
    specs=[s for s in schedule(args.role) if s[3] in ('position_only','scene_hidden','mixed')]
    if args.smoke:
        init();one(specs[0]);return
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        for i,_ in enumerate(pool.map(one,specs),1):
            if i%50==0:print(i,len(specs),flush=True)
if __name__=='__main__':main()

