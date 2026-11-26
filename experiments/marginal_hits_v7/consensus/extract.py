"""Extract source-direction features from official public neural inference, then attach labels separately."""
from pathlib import Path
import hashlib,json,os,sys, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,BUDGETS
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import load_model_class
OLD=ROOT/'experiments/source_identification_v6/mechanics/load_gate/best.pt'
SHA="6bdeec1868e8710ba083f18b0f9c264b515caf4452448f8415fde18cef5aea0c"
T=0.1580040000000000

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):
 f=p.with_name(p.name+f'.tmp.{os.getpid()}');f.write_text(json.dumps(v,allow_nan=False,indent=2));f.replace(p)
def init():
 global NET
 torch.set_num_threads(1)
 if digest(OLD)!=SHA:raise ValueError("Wrong baseline")
 ck=torch.load(OLD,map_location='cpu',weights_only=True);NET=load_model_class(HERE/'code')(**ck['model_kwargs'])
 r=NET.load_state_dict(ck['state_dict'],strict=False)
 if set(r.missing_keys)!={'hit_weights','hit_group_mode'} or r.unexpected_keys:raise RuntimeError(r)
 NET.eval()
def one(spec):
 role,sid,b,p,l=spec;to=HERE/'cache'/role/(sid+f'_{b}.npz')
 if to.exists():return
 s=open_world(sid,role);n=s.n_rows
 err=np.zeros((n,4,3),dtype='d' if role=='development' else 'f');parent=np.zeros((n,4,3),dtype='f') if role=='development' else None;dx=np.zeros((n,3,3,6),dtype='f');group=np.zeros((n,3,2),dtype='i2');seen=np.zeros(n,dtype='u1')
 with torch.inference_mode():
  for ep in episodes(s,b,19361 if role=='train' else 21573,p,l):
   cache=NET.condition(ep.context()['inputs'])
   for k in range(0,len(ep.query_rows),512):
    ids=ep.query_rows[k:k+512];pub=ep.task(ids)['inputs'];out,signals,g=NET.components(pub,cache)
    if parent is not None:parent[ids]=out['parts'][:,:,:3].numpy()
    targets=ep.numeric(ids)[1];err[ids]=out['parts'][:,:,:3].double().numpy()-targets['source_position_mean_mm']
    if not np.isfinite(signals).all() or g.min()<0 or g.max()>=1536:raise ValueError('Invalid public features')
    dx[ids]=signals;group[ids]=g;seen[ids]+=1
 if not np.all(seen==1) or not np.isfinite(err).all():raise ValueError('Incomplete')
 tmp=to.with_suffix('.tmp.npz');np.savez(tmp,err=err,dx=dx,group=group,model=s.model,scene=sid,b=b,**({'parent_parts':parent} if parent is not None else {}));tmp.replace(to)
def main():
 p=argparse.ArgumentParser();p.add_argument('role',choices=['train','development','smoke']);p.add_argument('--workers',type=int,default=30);a=p.parse_args()
 if Path(sys.executable).parent.parent.name!='genshin':raise ValueError('Use genshin')
 role='train' if a.role=='smoke' else a.role
 specs=[(r,sid,b,pr,la) for r,sid,sz,pr,la in schedule(role) for b in (BUDGETS if r=='development' else [sz])]
 if a.role=='smoke':specs=specs[:2]
 if role=='development' and not (HERE/'trained.json').exists():raise ValueError("Fit all candidates before development")
 (HERE/'cache'/role).mkdir(parents=True,exist_ok=True)
 with ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
  for k,_ in enumerate(pool.map(one,specs),1):
   if k%500==0:print(k,len(specs),flush=True)
 print('Finished',role,len(specs),flush=True)
if __name__=='__main__':main()

