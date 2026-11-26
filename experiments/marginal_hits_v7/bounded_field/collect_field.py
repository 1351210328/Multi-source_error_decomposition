import argparse,hashlib,os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
V=ROOT/'experiments/source_identification_v6/mechanics/load_gate';POST=H.parent/'geometry_prior'
for p in (ROOT,V/'code',POST):sys.path.insert(0,str(p))
from inference.predict import FrozenScenePredictor
from experiments.world_sources_v4.model.collect import schedule
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,BUDGETS
import posterior
from posterior_field import update
def init():
    global net
    torch.set_num_threads(1);net=FrozenScenePredictor(V/'best.pt').model.eval()
def run(spec):
    role,sid,b,profile,layout=spec;dest=H/'cache'/role/(sid+f'_{b}.npz')
    if dest.exists():return
    seed={'train':19361,'development':21573}[role];sc=open_world(sid,role)
    errs=[];deltas=[];groups=[]
    with torch.inference_mode():
        for ep in episodes(sc,b,seed,profile=profile,layout=layout):
            pub=ep.context()['inputs'];c=net.condition(pub);active=posterior.active(pub)
            if active:
                sample=net(ep.task(ep.query_rows[:1])['inputs'],support_cache=c)
                g=posterior.fit(pub,sample['completion']);state=update(pub,g)
            for start in range(0,len(ep.query_rows),512):
                ids=ep.query_rows[start:start+512];q=ep.task(ids)['inputs'];ref=net(q,support_cache=c);known=ref['parts'][:,:3,:3]
                e=ref['parts'][:,:,:3].double().numpy()-ep.numeric(ids)[1]['source_position_mean_mm']
                if active and state is not None:
                    mu=posterior.known_positions(q,g);bp=posterior.known_positions(q,state)
                    d=np.stack([(mu-known).numpy(),(bp-mu).numpy()],1)
                else:d=np.zeros((len(ids),2,3,3))
                errs.append(e.astype('f'));deltas.append(d.astype('f'));groups.append(np.full(len(ids),posterior.group_key(pub) if active else -1))
    tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,err=np.concatenate(errs),delta=np.concatenate(deltas),group=np.concatenate(groups),profile=profile,b=b);tmp.replace(dest)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--role',default='train',choices=('development','train'));ap.add_argument('--pilot',type=int,default=0);ap.add_argument('--workers',type=int,default=20);a=ap.parse_args()
    jobs=[s for s in schedule(a.role) if s[3] in ('position_only','mixed','scene_hidden')]
    if a.role=='development':jobs=[(r,sid,b,p,l) for r,sid,_,p,l in jobs for b in BUDGETS]
    jobs.sort(key=lambda j:hashlib.sha256(repr(j).encode()).digest())
    if a.pilot:jobs=jobs[:a.pilot]
    (H/'cache'/a.role).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(a.workers,initializer=init) as pool:
        for i,_ in enumerate(pool.map(run,jobs),1):
            if i%32==0:print(i,len(jobs),flush=True)
if __name__=='__main__':main()

