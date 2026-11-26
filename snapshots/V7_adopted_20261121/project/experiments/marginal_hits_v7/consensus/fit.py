"""Exact coordinate maximization of individual source hit counts; all training installations."""
import ctypes
import itertools
import time
from collections import Counter
from pathlib import Path
import numpy as np
from extract import HERE,ROOT,T,digest,put
from experiments.world_sources_v4.data.world_data import scene_ids
G=1536;D=6;N=6024995

def func():
 f=ctypes.CDLL(str(HERE/'hard.so')).fit
 f.argtypes=[ctypes.c_int]*6+[ctypes.c_double]+[ctypes.c_void_p]*4+[ctypes.c_int];f.restype=None
 return f
def run(f,n,s,d,mode,guard,min_n,x,g,e,w,t,threads):
 f(n,s,d,mode,guard,min_n,t,*[k.ctypes.data for k in (x,g,e,w)],threads)
def check():
 r=np.random.default_rng(516);n=91;dx=r.normal(0,.3,(n,3,3,D)).astype('f');gr=np.zeros((n,3,2),dtype='i2')
 e0=r.normal(0,.3,(n,4,3));t=.2
 for guard in (0,1):
  w=np.zeros((3,G,D),dtype='f');e=e0.copy()
  for s,d in [(2,3),(2,1),(0,0),(1,2)]:
   ive=-1 if s==0 else 1.
   old=e.copy();before=w.copy();prior=w[s,0,d];v=dx[:,s,:,d].astype('d');counts=[];coeff=[]
   for k in np.arange(-32,33)/32:
    l1=np.abs(before[s,0]).sum()-abs(prior)+abs(k)
    if s>0 and l1>1:continue
    inc=(k-prior)*v
    c=np.array([(abs(old[:,s]+inc)<=t).sum(),(abs(old[:,3]-inc)<=t).sum()])
    counts.append(c);coeff.append(k)
   neutral=counts[coeff.index(prior)];choices=[(c,k) for c,k in zip(counts,coeff) if not guard or np.all(c>=neutral)]
   opt=min(choices,key=lambda ck:(-sum(ck[0]),abs(ck[1]-prior),abs(ck[1]),ck[1]))[1]
   run(func(),n,s,d,0,guard,0,dx,gr,e,w,t,1)
   assert w[s,0,d]==opt and abs((e[:,s]-(old[:,s]+(opt-prior)*v))).max()<1e-12
 print('All hard interval checks agree with direct enumeration',flush=True)
def hits(e):
 count=np.zeros(4,dtype='i8')
 for k in range(0,len(e),65536):count+=(abs(e[k:k+65536])<=T).sum((0,2))
 return count

def main():
 check()
 files=sorted((HERE/'cache/train').glob('phys_*.npz'))
 if len(files)!=3013:raise ValueError(f"Training cache incomplete: {len(files)}")
 i=0;ids=set();models=Counter()
 dx=np.empty((N,3,3,D),dtype='f');base=np.empty((N,4,3),dtype='f');group=np.empty((N,3,2),dtype='i2')
 for path in files:
  with np.load(path,allow_pickle=False) as z:
   v=z['err'];s=slice(i,i+len(v));sid=str(z['scene'])
   if sid in ids:raise ValueError("Duplicated")
   ids.add(sid);models[str(z['model'])]+=1;dx[s]=z['dx'];base[s]=v;group[s]=z['group'];i+=len(v)
 if i!=N or ids!=set(scene_ids('train')):raise ValueError('Train membership')
 print("TRAIN",len(ids),N,base.shape,flush=True)
 fn=func();basehits=hits(base);rec={};orders=list(itertools.product(range(3),range(D)));sums=basehits.sum()
 for idx,mode in enumerate(('coarse','detailed')):
  for gd,go in enumerate(('marginal','pareto')):
   e=base.astype('d');w=np.zeros((3,G,D),dtype='f');last=sums
   for epoch,order in enumerate((orders,list(reversed(orders))),1):
    for s,d in order:
     run(fn,N,s,d,idx,gd,300 if not idx else 1500,dx,group,e,w,T,24)
    name=f'{mode}_{go}_e{epoch}';cnt=hits(e)
    if cnt.sum()<last or (gd and np.any(cnt<basehits)):raise ArithmeticError((name,cnt,basehits,last))
    if np.max(np.abs(w[1:]).sum(-1))>1.:raise ArithmeticError("Mechanical gain exceeded")
    last=cnt.sum();np.save(HERE/(name+'.npy'),w)
    rec[name]=dict(mode=idx,objective=go,sweep=epoch,raw_hits=cnt.tolist(),marginals=(cnt/(3*N)).tolist(),mean=float(cnt.mean()/(3*N)),weight_sha=digest(HERE/(name+'.npy')))
    print(name,round(rec[name]['mean'],6),np.round(rec[name]['marginals'],5),flush=True)
 put(HERE/'trained.json',dict(training_scenes=len(ids),rows=N,robot_types=len(models),model_counts=models,baseline=(basehits/(3*N)).tolist(),candidates=rec,
     inputs={f:digest(HERE/f) for f in ('fit.py','hard.cpp','protocol.json','fit_design.json','constraints.json','code/model.py','code/marginal_features.py','extract.py')}))
if __name__=='__main__':main()

