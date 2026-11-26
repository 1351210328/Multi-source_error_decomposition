"""Learn source-wise transfer of the teacher refinement using a held-out subset of training installations."""
import hashlib,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
H=Path(__file__).resolve().parent;P=H.parent;sys.path.insert(0,str(P))
import collect as c,posterior,teacher
from fit import apply
wg=np.asarray(json.loads((P/'weights.json').read_bytes())['weights'])

def init():
 c.init();global HEAD
 ck=torch.load(H/'head.pt',weights_only=True,map_location='cpu');HEAD=teacher.ParameterHead(ck['width']);HEAD.load_state_dict(ck['state']);HEAD.eval()
def run(spec):
 _,sid,b,profile,layout=spec
 with np.load(P/'cache/train'/(sid+f'_{b}.npz')) as ar:e=ar['err'];d=ar['delta'];keys=ar['key']
 good=keys>=0
 if not good.any():return None
 sc=c.open_world(sid,'train');offset=0;other=d.copy()
 with torch.inference_mode():
  for ep in c.episodes(sc,b,19361,profile=profile,layout=layout):
   n=len(ep.query_rows)
   if not good[offset:offset+n].any():offset+=n;continue
   pc=ep.context()['inputs'];cache=c.NET.condition(pc);o=c.NET(ep.task(ep.query_rows[:1])['inputs'],support_cache=cache)
   base=posterior.fit(pc,o['completion']);best=teacher.adjusted(pc,base,HEAD)
   for j in range(0,n,512):
    ix=ep.query_rows[j:j+512];pub=ep.task(ix)['inputs'];dif=posterior.known_positions(pub,best)-posterior.known_positions(pub,base)
    other[offset+j:offset+j+len(ix)]+=dif.numpy()
   offset+=n
 ga=apply(e,d,keys,wg);te=apply(e,other,keys,wg);return ga[good],(te-ga)[good,:3],keys[good]
def main():
 rows=[s for s in c.specs('train') if int(hashlib.sha256(('head-val/'+s[1]).encode()).hexdigest()[:8],16)%8==0]
 with ProcessPoolExecutor(20,initializer=init) as pool:data=[v for v in pool.map(run,rows) if v is not None]
 e,d,k=(np.concatenate(a) for a in zip(*data));g=np.zeros((4,3))
 for key in range(4):
  select=k==key;err=e[select];dd=d[select];shift=np.zeros_like(dd)
  if not len(err):continue
  for _ in range(2):
   for si in range(3):
    unc=err[:,3]-(shift.sum(1)-shift[:,si])
    best=(abs(err[:,si]+shift[:,si])<=.158004).sum()+(abs(unc-shift[:,si])<=.158004).sum()
    for gain in [-.25,.25,.5,1.,1.5]:
     cc=gain*dd[:,si];score=(abs(err[:,si]+cc)<=.158004).sum()+(abs(unc-cc)<=.158004).sum()
     if score>best:best=score;g[key,si]=gain
    shift[:,si]=g[key,si]*dd[:,si]
 rec=dict(gains=g.tolist(),fit_installations_available=len(rows),active_installations=len(data),scored_rows=len(e),source='only within-train reserved installations, same as teacher-monitor set')
 (H/'transfer_gains.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec)
if __name__=='__main__':main()
