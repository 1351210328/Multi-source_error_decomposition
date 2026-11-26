"""Greedy conditional modal actions trained on hard source-by-source counts."""
import ctypes,json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;S=P.parent
sys.path[:0]=[str(P/'code'),str(S)]
from extract import T,digest,put
from experiments.world_sources_v4.data.world_data import scene_ids
from public_policy import features,actions,GAINS
N=6024995;NT=20
lib=ctypes.CDLL(str(P/'tree.so'))
fw=lib.rewards;fw.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double]+[ctypes.c_void_p]*3+[ctypes.c_int];fw.restype=None
fl=lib.level;fl.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*4+[ctypes.c_int];fl.restype=None
def ptr(x):return x.ctypes.data
def count(e):
 out=np.zeros(4,dtype='i8')
 for k in range(0,len(e),50000):out+=(abs(e[k:k+50000])<=T).sum((0,2))
 return out
def sparse_action(e,dx,s,a,gain):
 for begin in range(0,len(a),50000):
  idx=np.flatnonzero(a[begin:begin+50000]>0)+begin;act=a[idx]-1
  step=gain*dx[idx,s,:,act//6].astype('d')*GAINS[act%6,None]
  e[idx,s]+=step;e[idx,3]-=step
def fit_source(X,r,depth):
 n,f=X.shape;tree=np.zeros((64,3),dtype='i2');tree[:,0]=-1
 ids=np.ones(n,dtype='i2');active=np.ones(n,dtype=bool)
 for k in range(depth):
  size=2**k;leaf=np.where(active,ids-size,-1).astype('i2');best=np.empty((size,5),dtype='i')
  fl(n,f,size,6000,ptr(X),ptr(r),ptr(leaf),ptr(best),NT)
  for j,(feat,obj,cut,l,ri) in enumerate(best):
   loc=size+j
   if cut<0:tree[loc,2]=l;continue
   tree[loc,:2]=(feat,cut);tree[loc*2,2]=l;tree[loc*2+1,2]=ri
  take=active&(tree[ids,0]>=0);ix=np.flatnonzero(take)
  ids[ix]=2*ids[ix]+(X[ix,tree[ids[ix],0]]>tree[ids[ix],1]).astype('i2');active=take
  if not np.any(take):break
 return tree
def verify_solver():
 rng=np.random.default_rng(147);n=14000
 X=rng.integers(0,4,(n,3),dtype='u1');r=rng.integers(0,7,(n,37),dtype='u1')
 tree=fit_source(X,r,1);y=actions(X,tree);obs=int(r[np.arange(n),y].sum());expected=int(r.sum(0).max())
 for x in X.T:
  for q in range(4):
   a=x<=q
   if min(a.sum(),(~a).sum())>=6000:expected=max(expected,int(r[a].sum(0).max()+r[~a].sum(0).max()))
 assert obs==expected
 print("Stump matches brute-force 37-action rewards and all legal partitions",flush=True)
def main():
 verify_solver()
 ids=set();files=sorted((S/'cache/train').glob('phys_*.npz'));e0=np.empty((N,4,3),dtype='f');dx=np.empty((N,3,3,6),dtype='f')
 segs=[[] for _ in range(3)];k=0
 for file in files:
  with np.load(file,allow_pickle=False) as z:
   e=z['err'];v=z['dx'];g=z['group'];i=slice(k,k+len(e));e0[i]=e;dx[i]=v;sid=str(z['scene'])
   for s in range(3):segs[s].append(features(v,g,s))
   if sid in ids:raise ValueError('Duplicate train installation')
   ids.add(sid);k+=len(e)
 if k!=N or ids!=set(scene_ids('train')):raise ValueError("Incomplete train")
 X=[np.concatenate(a) for a in segs];del segs
 print('Loaded all training data',N,[a.shape for a in X],flush=True)
 base=count(e0.astype('d'));stats={}
 for depth in (3,5):
  e=e0.astype('d');trees=np.zeros((3,64,3),dtype='i2');trees[:,:,0]=-1
  for phase,order in [(1,(0,1,2)),(2,(2,1,0))]:
   for s in order:
    if phase==2:prior=actions(X[s],trees[s]);sparse_action(e,dx,s,prior,-1)
    else:prior=np.zeros(N,dtype='i2')
    r=np.empty((N,37),dtype='u1');fw(N,s,T,ptr(e),ptr(dx),ptr(r),NT)
    tree=fit_source(X[s],r,depth);act=actions(X[s],tree);rew=r[np.arange(N),act].sum(dtype='i8');old=r[np.arange(N),prior].sum(dtype='i8')
    if rew>=old:trees[s]=tree
    else:act=prior
    sparse_action(e,dx,s,act,1);del r
    print('fit',depth,phase,s,int(rew-old),flush=True)
   name=f'policy_d{depth}_e{phase}';cnt=count(e);np.save(P/(name+'.npy'),trees)
   stats[name]={'mean':float(cnt.mean()/(3*N)),'source':(cnt/(3*N)).tolist(),'sha256':digest(P/(name+'.npy'))}
   print(name,stats[name]['mean'],stats[name]['source'],flush=True)
 put(P/'trained.json',dict(rows=N,train_installations=len(ids),baseline=(base/(3*N)).tolist(),methods=stats,target=T,
    sha={n:digest(p) for n,p in [('protocol',S/'policy_protocol.json'),('fit',P/'fit_policy.py'),('kernel',P/'tree.cpp'),('features',P/'code/public_policy.py')]}))
if __name__=='__main__':main()

