"""Evaluate the frozen privileged parameter head on public-input queries. All source gains are frozen from train."""
from pathlib import Path
import sys,os,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
H=Path(__file__).resolve().parent;P=H.parent;sys.path.insert(0,str(P))
import collect as c
import posterior,teacher
from fit import apply
weights=np.asarray(json.loads((P/'weights.json').read_bytes())['weights'])
def init():
 c.init()
 global HEAD
 store=torch.load(H/'head.pt',weights_only=True,map_location='cpu')
 HEAD=teacher.ParameterHead(store['width']);HEAD.load_state_dict(store['state']);HEAD.eval()
def run(spec):
 role,sid,b,profile,layout=spec;dst=H/'dev'/(sid+f'_{b}.npz')
 if dst.exists():return
 with np.load(P/'cache/development'/dst.name,allow_pickle=False) as z:
  old=z['err'];orig=z['delta'];key=z['key']
 post=orig.copy()
 if np.any(key>=0):
  sc=c.open_world(sid,'development');off=0
  with torch.inference_mode():
   for ep in c.episodes(sc,b,21573,profile=profile,layout=layout):
    n=len(ep.query_rows)
    if not np.any(key[off:off+n]>=0):off+=n;continue
    pub=ep.context()['inputs'];cache=c.NET.condition(pub);b0=c.NET(ep.task(ep.query_rows[:1])['inputs'],support_cache=cache)
    state=posterior.fit(pub,b0['completion']);changed=teacher.adjusted(pub,state,HEAD)
    for st in range(0,n,512):
     ix=ep.query_rows[st:st+512];p=ep.task(ix)['inputs']
     diff=posterior.known_positions(p,changed)-posterior.known_positions(p,state)
     post[off+st:off+st+len(ix)]+=diff.numpy()
    off+=n
 a=apply(old,orig,key,weights);n=apply(old,post,key,weights)
 g=np.asarray(json.loads((H/'transfer_gains.json').read_bytes())['gains'])
 bounded=n.copy();bounded[:]=a
 active=key>=0
 moved=(n[active,:3]-a[active,:3])*g[key[active],:,None]
 bounded[active,:3]+=moved;bounded[active,3]-=moved.sum(1)
 e=np.stack([old,a,n,bounded]);hit=np.sum(np.abs(e)<=.158004,(1,),dtype=np.int64);sse=np.sum(np.square(e.astype(np.float64)),axis=1)
 tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez(f,count=hit,sse=sse,n=len(old),sid=sid,budget=b,profile=profile,high_pose=np.sum(np.abs(e[:,key>=2])<=.158004,axis=1),high_n=np.sum(key>=2))
 os.replace(tmp,dst)
def main():
 if not (H/'transfer_gains.json').exists():
  import subprocess
  subprocess.run([sys.executable,str(H/'transfer_gain.py')],check=True)
 (H/'dev').mkdir(exist_ok=True)
 seq=list(c.specs('development'))
 with ProcessPoolExecutor(23,initializer=init) as pool:
  for i,_ in enumerate(pool.map(run,seq),1):
   if i%100==0:print(i,flush=True)
 records=[]
 for r in seq:
  with np.load(H/'dev'/(r[1]+f'_{r[2]}.npz'),allow_pickle=False) as z:records.append({k:z[k] for k in z.files})
 rows=np.array([int(z['n']) for z in records]);h=np.stack([z['count'] for z in records]);s=np.stack([z['sse'] for z in records]);pr=np.array([str(z['profile']) for z in records]);budget=np.array([int(z['budget']) for z in records]);angle=np.stack([z['high_pose'] for z in records]);an=np.array([z['high_n'] for z in records])
 def agg(mask):
  nh=rows[mask].sum();hh=h[mask].sum(0)
  return dict(rows=int(nh),count=hh.tolist(),pooled=(hh.sum((1,2))/(12*nh)).tolist(),sources=(hh.sum(2)/(3*nh)).tolist(),rms=np.sqrt(s[mask].sum(0).sum(2)/nh).tolist())
 rec={'all':agg(rows>0),'by_profile':{k:agg(pr==k) for k in sorted(set(pr))},'by_budget':{str(k):agg(budget==k) for k in sorted(set(budget))},
     'high_angular_support_pooled':(angle.sum((0,2,3))/(12*an.sum())).tolist(),'methods':['frozen_v6','Gaussian','privileged-lowdim-corrector','train-selected-teacher-transfer']}
 (H/'dev_results.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec['all'])
if __name__=='__main__':main()
