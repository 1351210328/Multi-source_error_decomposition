"""Train a conservative empirical margin estimator using development only for final evaluation."""
import json,sys,hashlib,os
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;TOL=.158004
GAINS=(-.5,-.25,.1,.25,.5,.75,1.,1.25)
RADII=(.05,TOL,.45,1.3,10000.)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def correction(d,g,r):
 norm=torch.linalg.norm(d,dim=-1,keepdim=True)
 return g*d*(r/norm.clamp_min(1e-10)).clamp(max=1.)
def apply(errors,delta,keys,weight):
 e=errors.copy();sh=np.zeros_like(delta)
 for k in range(4):
  ids=keys==k
  if not ids.any():continue
  for s in range(3):
   g,r=weight[k,s]
   if g==0:continue
   d=delta[ids,s];norm=np.linalg.norm(d,axis=-1,keepdims=True)
   sh[ids,s]=g*d*np.minimum(1.,r/np.maximum(norm,1e-10))
 e[:,:3]+=sh;e[:,3]-=sh.sum(1)
 return e
def train(files):
 items=[[] for _ in range(4)]
 for p in files:
  with np.load(p,allow_pickle=False) as a:
   key=a['key'];e=a['err'];d=a['delta']
   for k in np.unique(key):
    if k>=0:
     idx=key==k;items[k].append((e[idx],d[idx]))
 weights=np.zeros((4,3,2));weights[:,:,1]=10000.
 for k,ds in enumerate(items):
  if not ds:continue
  e,d=(torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*ds));base=e.clone()
  pred=torch.zeros_like(d)
  for epoch in range(3):
   for s in range(3):
    moved=pred.sum(1)-pred[:,s];pre=e[:,s];unk=e[:,3]-moved
    best=int(((pre+pred[:,s]).abs()<=TOL).sum()+((unk-pred[:,s]).abs()<=TOL).sum())
    for r in RADII:
     unit=correction(d[:,s],1.,r)
     for g in GAINS:
      c=unit*g;count=int(((pre+c).abs()<=TOL).sum()+((unk-c).abs()<=TOL).sum())
      if count>best:
       best=count;weights[k,s]=[g,r]
    new=correction(d[:,s],*weights[k,s]);pred[:,s]=new
  e=base.clone();e[:,:3]+=pred;e[:,3]-=pred.sum(1)
  print('band',k,len(d),'train hit',float((base.abs()<=TOL).float().mean()),float((e.abs()<=TOL).float().mean()),'gains',weights[k].tolist(),flush=True)
 return weights
def metrics(err):
 return np.sum(np.abs(err)<=TOL,axis=0,dtype=np.int64),np.sum(np.square(err.astype(np.float64)),axis=0)
def manifest(x):return hashlib.sha256('\n'.join(p.name for p in x).encode()).hexdigest()
def main():
 trainfiles=sorted((H/'cache/train').glob('*.npz'));devfiles=sorted((H/'cache/development').glob('*.npz'))
 if len(trainfiles)!=3013 or len(devfiles)!=433*6:raise ValueError('Incomplete independent splits')
 reg={'threshold_mm':TOL,'gains':GAINS,'trust_radii_mm':RADII,'epochs':3,'calibration_features':'angular support >=4 and support size >=64',
      'objective':'train-only pooled count of 4 position sources times 3 world axes; projected vector transfer from unknown, preserving frozen total',
      'train_files':manifest(trainfiles),'dev_files':manifest(devfiles),'prior_hash':sha(H/'prior.json'),'posterior_hash':sha(H/'posterior.py')}
 (H/'fit_protocol.json').write_text(json.dumps(reg,indent=2)+'\n')
 weights=train(trainfiles)
 (H/'weights.json').write_text(json.dumps({'weights':weights.tolist(),'tolerance':TOL,'training_scene_count':len(trainfiles)},indent=2)+'\n')
 records={}
 for role,files in [('train',trainfiles),('development',devfiles)]:
  rows=[];nn=[];hits=[];sse=[];profiles=[];models=[];budgets=[];angle=[];basc=[];pose_n=[]
  for p in files:
   with np.load(p,allow_pickle=False) as a:
    old=a['err'];d=a['delta'];key=a['key'];new=apply(old,d,key,weights)
    rr=[];ss=[];ang=[];ba=[];ns=[]
    for v in [old,new]:
     h,s=metrics(v);rr.append(h);ss.append(s)
     ang.append(metrics(v[key>=2])[0]);ba.append(metrics(v[(key>=0)&(key<2)])[0])
    ns=[int((key>=2).sum()),int(((key>=0)&(key<2)).sum()),int((key<0).sum())]
    rows.append(str(a['sid']));nn.append(len(old));hits.append(rr);sse.append(ss);angle.append(ang);basc.append(ba);pose_n.append(ns)
    models.append(str(a['model']));profiles.append(str(a['profile']));budgets.append(int(a['budget']))
  n=np.asarray(nn);hits=np.stack(hits);sse=np.stack(sse);bn=np.array(budgets);pr=np.array(profiles);angle=np.stack(angle);basc=np.stack(basc);pose_n=np.asarray(pose_n)
  def sumstats(idx):
   count=int(n[idx].sum());x=hits[idx].sum(0);r=sse[idx].sum(0)
   return dict(rows=count,count=x.tolist(),pooled=(x.sum((1,2))/(12*count)).tolist(),per_source=(x.sum(2)/(3*count)).tolist(),vector_rms=np.sqrt(r.sum(2)/count).tolist())
  record=dict(all=sumstats(np.ones(len(n),bool)),by_budget={str(b):sumstats(bn==b) for b in sorted(set(bn))},by_profile={str(m):sumstats(pr==m) for m in sorted(set(pr))})
  for nm,arr,counts in [('pose_observed',angle,pose_n[:,0]),('pose_sparse_or_missing',basc,pose_n[:,1])]:
   record[nm]={}
   for group in ['all',*sorted(set(pr))]:
    ix=np.ones(len(n),bool) if group=='all' else pr==group
    nr=int(counts[ix].sum());hs=arr[ix].sum(0)
    if nr:record[nm][str(group)]=dict(rows=nr,count=hs.tolist(),pooled=(hs.sum((1,2))/(12*nr)).tolist(),per_source=(hs.sum(2)/(3*nr)).tolist())
  records[role]=record
  np.savez_compressed(H/(role+'_scene_counts.npz'),sid=rows,budget=budgets,model=models,profile=pr,rows=n,hits=hits,sse=sse,pose_count=pose_n,pose_hits=angle,low_pose_hits=basc)
 (H/'results.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
 print('develop',records['development']['all'],flush=True)
if __name__=='__main__':main()
