"""Train the mass-specific constrained source transfer and lock it using only the development role."""
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import importlib.util
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;M=HERE.parent;sys.path.insert(0,str(M))
spec=importlib.util.spec_from_file_location('mechanics_fit',M/'fit.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
GRID=list(product(range(2),(0.,.25,.5,.75,1.)))
def gates(role):
    maps=json.loads((HERE/'public_masks.json').read_bytes());seq=[]
    for p in sorted((M/'cache'/role).glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            sid=str(z['scene']);ids=z['id'];i=0
            for yes,n,sha in maps[sid]:
                if hashlib.sha256(ids[i:i+n].tobytes()).hexdigest()!=sha:raise ValueError('Gate not aligned to query identities')
                seq.append(np.full(n,yes,dtype=bool));i+=n
            if i!=len(ids):raise ValueError('Missing fold entries')
    return torch.from_numpy(np.concatenate(seq)).cuda()
def trial(d,mask,weights):
    s=torch.zeros((4,3),device=mask.device,dtype=torch.float64);h=torch.zeros_like(s);j=torch.zeros(3,device=mask.device,dtype=torch.int64);w=torch.zeros((),device=mask.device,dtype=torch.int64);n=0
    for ids in mask.nonzero().flatten().split(131072):
        e=d['err'][ids].clone();n+=len(ids)
        if weights:
            for local,coef in weights:
                idx=local(ids);t,g=coef
                v=d['bank'][ids[idx],2,:,t]*g;e[idx,2]+=v;e[idx,3]-=v
        hit=e.abs()<=f.TOL;s+=e.square().sum(0,dtype=torch.float64);h+=hit.sum(0);j+=hit.all(1).sum(0);w+=hit.all(1).all(1).sum()
    return dict(n=n,ss=s.cpu().numpy(),h=h.cpu().numpy(),j=j.cpu().numpy(),w=float(w))
def summ(rec):
    n=rec['n'];return {'n':n,'source_hits':(rec['h'].sum(1)/(3*n)).tolist(),'joint_position':float(rec['j'].sum()/(3*n)),'joint_xyz':rec['w']/n,'vector_rms':np.sqrt(rec['ss'].sum(1)/n).tolist()}
def fit(d,allowed,grouped):
    inferred=[];log=[]
    for large in ([False,True] if grouped else [None]):
        sel=allowed if large is None else allowed&((d['budget']>=64)==large)
        base=summ(trial(d,sel,None));scores=[]
        for t,g in GRID:
            rec=summ(trial(d,sel,[(lambda idx:torch.ones_like(idx,dtype=torch.bool),(t,g))]))
            loss=np.maximum(0,np.asarray(base['source_hits'])-rec['source_hits']).max()
            scores.append((loss,-rec['joint_position'],g,t,rec))
        winner=min(scores,key=lambda z:z[:4]);_,_,g,t,sc=winner
        inferred.append((t,g));log.append(dict(large=large,w=t,g=g,train_reference=base,train_fit=sc))
    return inferred if grouped else inferred*2,log
def weights(d,mask,gs):
    return [(lambda ids:mask[ids]&(d['budget'][ids]<64),gs[0]),(lambda ids:mask[ids]&(d['budget'][ids]>=64),gs[1])]
@torch.inference_mode()
def main():
    torch.set_num_threads(2);tr=f.load('train',torch.device('cuda'));yes=gates('train')
    fitted={name:fit(tr,yes,name=='banded') for name in ('global','banded')};del tr,yes
    dv=f.load('development',torch.device('cuda'));yes=gates('development');allmask=torch.ones_like(yes);true_counts={}
    out={};eligible=[];params={};train={}
    methods=[('incumbent',None)]+[(k,v[0]) for k,v in fitted.items()]
    for name,g in methods:
        we=weights(dv,yes,g) if g is not None else []
        out[name]={'all':summ(trial(dv,allmask,we)),'qualifying':summ(trial(dv,yes,we)),
                   'by_budget':{str(n):summ(trial(dv,dv['budget']==n,we)) for n in (8,16,32,64,128,256)}}
        if g is None:continue
        v=out[name]['all'];r=out['incumbent']['all'];params[name]=g;train[name]=fitted[name][1]
        if all(a>=b for a,b in zip(v['source_hits'],r['source_hits'])) and v['joint_position']>r['joint_position']:eligible.append((-v['joint_position'],name!='global',name))
    best=min(eligible)[2] if eligible else 'incumbent'
    ck=torch.load(f.c.V5,weights_only=True,map_location='cpu');gains=torch.zeros(4,3,2)
    if best!='incumbent':
        for band in range(4):
            w,g=params[best][band%2];gains[band,2,w]=g
    ck['state_dict']['mechanical_gains']=gains;ck['load_sensor_stage']={'name':best,'policy':f.c.digest(HERE/'design.json')};torch.save(ck,HERE/'best.pt')
    f.c.atomic(HERE/'selection.json',{'chosen':best,'eligible':[c[2] for c in sorted(eligible)],'weights_sha256':f.c.digest(HERE/'best.pt'),'program':f.c.digest(__file__),'registered_plan':f.c.digest(HERE/'design.json'),
      'training':train,'gains':params,'methods':out,'qualification':'fully public physical parameters, all public load-group masses masked; restricted to declared world input','threshold_mm':f.TOL})
    print(best,params,out[best]['all'],out[best]['qualifying'],flush=True)
if __name__=='__main__':main()
