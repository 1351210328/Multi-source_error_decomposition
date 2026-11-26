"""Full-record GPU optimization and development-only evaluation of governed source allocations."""
import argparse
from collections import defaultdict
import gc
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from extract import HERE,ROOT,BASE,atomic,digest,load_model_class
N={'train':6024995,'development':5194110};B=8192;VALB=4096;TOL=.158004;MARGINS=(0.,.04,.12)

def load_data(role,device):
    paths=list((HERE/'cache'/role).glob('*.npz'))
    if len(paths)!=(3013 if role=='train' else 2598):raise ValueError('Incomplete '+role)
    # Sort into contiguous visibility/budget blocks for exact per-profile scoring.
    info=[]
    for p in paths:
        with np.load(p,allow_pickle=False) as a:info.append((int(a['budget']),str(a['profile']),p))
    info.sort();cpu={k:np.empty((N[role],*s),dtype='bool' if k=='mask' else 'float32') for k,s in [('x',(169,)),('base',(4,3)),('hint',(4,3)),('mask',(4,3)),('target',(4,3))]}
    offset=0;groups={}
    for budget,profile,p in info:
        with np.load(p,allow_pickle=False) as z:
            n=len(z['target']);sl=slice(offset,n+offset)
            for k in cpu:cpu[k][sl]=z[k]
            pair=(budget,profile)
            if pair not in groups:groups[pair]=[offset,offset+n]
            else:groups[pair][1]=offset+n
            offset+=n
    if offset!=N[role]:raise ValueError('Record count')
    data={}
    for k in list(cpu):data[k]=torch.from_numpy(cpu.pop(k)).to(device)
    return data,groups

def choices(head,kind,x,b,h,m):
    if kind=='pair':
        shifts,ok=head.candidates(b,h,m);u,ix=head.expected(x).masked_fill(~ok,-1e5).max(-1);move=shifts.gather(-1,ix[...,None]).squeeze(-1);out=[]
        for cut in MARGINS:
            yes=u>cut;jump=move*yes;v=u*yes
            q=torch.stack((v[:,0]+v[:,5],v[:,1]+v[:,4],v[:,2]+v[:,3]),-1).argmax(-1)
            d=torch.zeros_like(b)
            for k,(s,a) in enumerate(head.pairs):
                val=jump[:,k]*(q==min(k,5-k));d[:,s]+=val;d[:,a]-=val
            out.append(d)
        return out
    mu,sd,lp=head.parameters_for(x,b,h)
    opt=torch.cat((mu,.5*mu,(lp.exp()*mu).sum(-1,keepdim=True)),-1)
    mode=opt.gather(-1,head.probability(opt,mu,sd,lp).argmax(-1,keepdim=True)).squeeze(-1)*m
    zero=torch.zeros_like(mode);acts=[zero];valid=[torch.ones_like(m[:,3])]
    for anchor in range(4):
        for fac in (.5,1.):
            v=mode.clone()*fac;v[:,anchor]=0.;v[:,anchor]=-v.sum(1);acts.append(v);valid.append(m[:,anchor])
        for s in range(4):
            if s==anchor:continue
            v=zero.clone();v[:,s]=mode[:,s];v[:,anchor]=-mode[:,s];acts.append(v);valid.append(m[:,anchor]&m[:,s])
    acts.append(mode-m*mode.sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1));valid.append(valid[0])
    bank=torch.stack(acts,-1);p=head.probability(bank,mu,sd,lp).sum(1).masked_fill(~torch.stack(valid,-1),-1e5)
    best,idx=p.max(-1)
    val=bank.gather(-1,idx[:,None,:,None].expand(-1,4,-1,1)).squeeze(-1)
    return [val*((best-p[...,0])>=cut)[:,None,:] for cut in MARGINS]

@torch.inference_mode()
def evaluate(head,kind,data,groups):
    nmethods=1+len(MARGINS);res=[[] for _ in range(nmethods)];checked=False
    for (budget,profile),(lo,hi) in groups.items():
        hit=torch.zeros((nmethods,4,3),dtype=torch.int64,device=data['x'].device);ss=torch.zeros_like(hit,dtype=torch.float64)
        joint=hit[:,0].clone();whole=joint[:,0].clone()
        for l in range(lo,hi,VALB):
            sl=slice(l,min(l+VALB,hi));x,b,h,m,y=(data[k][sl] for k in ('x','base','hint','mask','target'))
            offers=choices(head,kind,x,b,h,m)
            if not checked:
                check=(head.choose if kind=='pair' else head.decide)(x,b,h,m,MARGINS[1])
                if not torch.equal(check,offers[1]):raise RuntimeError('Fast scoring differs from deployment')
                checked=True
            for i,d in enumerate([torch.zeros_like(b),*offers]):
                d=torch.cat((d[:,:3],-d[:,:3].sum(1,keepdim=True)),1)
                if i and l==lo and torch.max(torch.where(m,0,d).abs()).item()>0:raise ArithmeticError('Known physics changed')
                # Include float32 output rounding; cached residual labels describe the simulator truth to float32 residual precision.
                e=(b+d).double()-b.double()-y.double();a=e.abs()<=TOL
                hit[i]+=a.sum(0);ss[i]+=e.square().sum(0);joint[i]+=a.all(1).sum(0);whole[i]+=a.all(1).all(1).sum()
        for i in range(nmethods):
            res[i].append({'budget':budget,'profile':profile,'n':hi-lo,'hits':hit[i].tolist(),'sse':ss[i].tolist(),'joint':joint[i].tolist(),'whole':int(whole[i])})
    return [combine(rows) for rows in res]
def combine(rows):
    def tally(rs):
        n=sum(v['n'] for v in rs);h=np.sum([v['hits'] for v in rs],axis=0);sq=np.sum([v['sse'] for v in rs],axis=0)
        return {'rows':n,'hits':int(h.sum()),'trials':12*n,'pooled':float(h.sum()/(12*n)),'source_hits':(h.sum(1)/(3*n)).tolist(),
              'per_axis_source_hits':(h/n).tolist(),'source_vector_rms':np.sqrt(sq.sum(1)/n).tolist(),'joint_axis':float(sum(sum(v['joint']) for v in rs)/(3*n)),'all12':float(sum(v['whole'] for v in rs)/n)}
    return {'all':tally(rows),'by_budget':{str(k):tally([v for v in rows if v['budget']==k]) for k in sorted({v['budget'] for v in rows})},
        'by_profile':{k:tally([v for v in rows if v['profile']==k]) for k in sorted({v['profile'] for v in rows})}}

def main():
    a=argparse.ArgumentParser();a.add_argument('kind',choices=['pair','mixture']);a.add_argument('seed',type=int,choices=[401,1301]);args=a.parse_args()
    kind=args.kind;seed=args.seed
    if not (HERE/'coverage_complete.json').is_file():raise RuntimeError('Full records are not yet ready')
    torch.manual_seed(seed);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;dev=torch.device('cuda:0')
    tr,_=load_data('train',dev);dv,groups=load_data('development',dev)
    path=HERE/('pairwise/code' if kind=='pair' else 'code');ck=torch.load(BASE,weights_only=True,map_location='cpu')
    net=load_model_class(path)(**ck['model_kwargs']);net.load_state_dict(ck['state_dict'],strict=False)
    head=(net.pair_head if kind=='pair' else net.interval_head).to(dev)
    opt=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.001);rng=torch.Generator(device=dev);rng.manual_seed(seed)
    coeff=.18 if seed==401 else .8;methods={};baseline=None
    for epoch in range(1,17):
        lr=.00015+.00135*(1+math.cos(math.pi*(epoch-1)/15))*.5
        for g in opt.param_groups:g['lr']=lr
        start=time.monotonic();order=torch.randperm(N['train'],device=dev,generator=rng);acc=torch.zeros((),device=dev)
        for ix in order.split(B):
            x,b,h,m,y=(tr[k][ix] for k in ('x','base','hint','mask','target'))
            l=head.train_loss(x,b,h,m,y) if kind=='pair' else head.train_loss(x,b,h,m,y,coeff)
            if not l.isfinite():raise RuntimeError('Divergent model')
            opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.);opt.step();acc+=l.detach()*len(ix)
        print(kind,seed,epoch,float(acc/N['train']),round(time.monotonic()-start,2),flush=True)
        if epoch in (3,8,16):
            tag=f'{kind}_{seed}_e{epoch:02d}';results=evaluate(head,kind,dv,groups);baseline=results[0]
            # No copy of the large feature cache is included in a public checkpoint.
            st={k:v.detach().cpu() for k,v in net.state_dict().items()}
            pack=dict(ck,state_dict=st);pack['marginal_source_head']={'tag':tag,'registered_plan':digest(HERE/'design.json')}
            torch.save(pack,HERE/'candidates'/(tag+'.pt'))
            for margin,stats in zip(MARGINS,results[1:]):
                name=tag+f'_g{int(100*margin):02d}';methods[name]={'tag':tag,'kind':kind,'margin':margin,**stats}
                print(name,round(stats['all']['pooled'],8),flush=True)
            atomic(HERE/'candidates'/(f'{kind}_{seed}_progress.json'),{'methods':methods,'baseline':baseline,'completed_epoch':epoch})
    atomic(HERE/'candidates'/(f'{kind}_{seed}_finished.json'),{'methods':methods,'baseline':baseline,'complete_epochs':16,'training_rows_each_epoch':N['train'],'source_code':digest(__file__),'plan':digest(HERE/'design.json')})
if __name__=='__main__':main()
