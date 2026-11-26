import argparse,hashlib,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
H=Path(__file__).resolve().parent;ROOT=H.parents[2];sys.path.insert(0,str(ROOT))
V=ROOT/'experiments/source_identification_v6/mechanics/load_gate'
sys.path.insert(0,str(V/'code'))
import posterior
from inference.predict import FrozenScenePredictor
from experiments.fixed_tolerance_v5.model.extract import specs
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world
GATES=json.loads((V/'public_masks.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init():
 global NET
 torch.set_num_threads(1)
 NET=FrozenScenePredictor(V/'best.pt',V/'code').model.eval()
def get_old(archive,sid):
 err=archive['err'].copy();ix=archive['id'];offset=0
 for qualifies,n,digest in GATES[sid]:
  sl=slice(offset,offset+n)
  if hashlib.sha256(ix[sl].tobytes()).hexdigest()!=digest:raise ArithmeticError(sid)
  if qualifies:
   adj=.5*archive['bank'][sl,2,:,1];err[sl,2]+=adj;err[sl,3]-=adj
  offset+=n
 return err
def run(spec):
 role,sid,b,profile,layout=spec;dst=H/'cache'/role/(sid+f'_{b}.npz')
 if dst.exists():return
 sc=open_world(sid,role);eps=episodes(sc,b,19361 if role=='train' else 21573,profile=profile,layout=layout)
 archive_path=V.parent/'cache'/role/dst.name
 with np.load(archive_path,allow_pickle=False) as ar:
  err=get_old(ar,sid);allids=ar['id']
 delta=np.zeros((len(err),3,3),np.float32);keys=np.full(len(err),-1,np.int8);offset=0
 with torch.inference_mode():
  for ep in eps:
   c=ep.context()['inputs'];n=len(ep.query_rows)
   if not np.array_equal(ep.query_rows,allids[offset:offset+n]):raise ValueError('frozen fold differs')
   if posterior.active(c):
    cache=NET.condition(c);sample=NET(ep.task(ep.query_rows[:1])['inputs'],support_cache=cache)
    state=posterior.fit(c,sample['completion']);key=posterior.group_key(c)
    if state is not None:
     keys[offset:offset+n]=key
     for st in range(0,n,512):
      ids=ep.query_rows[st:st+512];pub=ep.task(ids)['inputs'];ref=NET(pub,support_cache=cache)
      mech=posterior.known_positions(pub,state);d=(mech-ref['parts'][:,:3,:3]).numpy()
      sl=slice(offset+st,offset+st+len(ids));delta[sl]=d
      if st==0:
       truth=ep.numeric(ids)[1]['source_position_mean_mm']
       if np.abs((ref['parts'][:,:,:3].numpy()-truth)-err[sl]).max()>2e-5:raise ValueError('cached v6 residual differs from public inference')
   offset+=n
 if not np.isfinite(delta).all():raise ValueError('bad mechanical delta')
 tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez(f,err=err,delta=delta,key=keys,profile=profile,model=sc.model,budget=b,sid=sid)
 os.replace(tmp,dst)
def main():
 cli=argparse.ArgumentParser();cli.add_argument('--workers',type=int,default=32);cli.add_argument('--pilot',action='store_true');a=cli.parse_args()
 seq=list(specs('train'))+list(specs('development'))
 seq.sort(key=lambda s:hashlib.sha256(repr(s).encode()).digest())
 if a.pilot:seq=[next(s for s in seq if s[3]=='scene_hidden'),next(s for s in seq if s[3]=='mixed'),next(s for s in seq if s[3]=='position_only')]
 for role in ['train','development']:(H/'cache'/role).mkdir(parents=True,exist_ok=True)
 with ProcessPoolExecutor(a.workers,initializer=init) as pool:
  for i,_ in enumerate(pool.map(run,seq,chunksize=1),1):
   if i%100==0:print(i,len(seq),flush=True)
 print('complete',len(seq),flush=True)
if __name__=='__main__':main()
