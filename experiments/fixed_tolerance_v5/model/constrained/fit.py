"""Fit a constrained position transfer stage on training rows, then lock on registered development rules."""
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
MODEL=HERE.parent
sys.path.insert(0,str(MODEL))
import importlib.util
spec=importlib.util.spec_from_file_location('main_tolerance_fit',MODEL/'fit.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)

GRID=[(False,x,y,z) for x,y,z in product((0.,.25,.5,.75,1.),(0.,.5,1.,1.5),(0.,.5,1.,1.5))]
GRID+=[(True,0.,y,z) for y,z in product((0.,.5,1.,1.5),repeat=2)]
NAMES=('global','global_with_install_margin','no_install_shift','v4_install_anchor','budget_band')

def head_predictions(data,head):
    n=len(data['err']);out=torch.empty((n,4,6),dtype=torch.float32,device=data['err'].device)
    for i in range(0,n,f.BS):
        sl=slice(i,min(i+f.BS,n));out[sl]=head(data['bank'][sl],data['ctx'][sl])
    return out

def band_ranges(bounds):
    return [(bounds[a][0],bounds[b][1]) for a,b in ((8,16),(32,64),(128,256))]

def evaluate_grid(d,pred,bounds,t):
    # Four individual counts and one four-source joint count per group, with exact equal row/axis weights.
    out=np.zeros((3,len(GRID),5));old=np.zeros((3,5));counts=[]
    for h,(start,end) in enumerate(band_ranges(bounds)):
        counts.append((end-start)*3);agg=torch.zeros((len(GRID),5),dtype=torch.int64,device=t.device);v4=torch.zeros(5,dtype=torch.int64,device=t.device)
        for i in range(start,end,131072):
            sl=slice(i,min(i+131072,end));err=d['err'][sl,:,:3];op=d['delta4'][sl,:,:3];step=pred[sl,:3,:3]
            hit=(err+op).abs()<=t;v4[:4]+=hit.sum((0,2));v4[4]+=hit.all(1).sum()
            for j,(anchor,a,b,c) in enumerate(GRID):
                si=op[:,0] if anchor else step[:,0]*a;sj=step[:,1]*b;sp=step[:,2]*c
                hit=torch.stack(((err[:,0]+si).abs()<=t,(err[:,1]+sj).abs()<=t,(err[:,2]+sp).abs()<=t,(err[:,3]-(si+sj+sp)).abs()<=t),1)
                agg[j,:4]+=hit.sum((0,2));agg[j,4]+=hit.all(1).sum()
        old[h]=v4.cpu().numpy();out[h]=agg.cpu().numpy()
    return out,old,np.array(counts)

def select_grid(name,stats,old,n):
    subset=list(range(3)) if name!='budget_band' else None
    domains=[[h] for h in range(3)] if subset is None else [subset]
    gains=[];picks=[]
    for mask in domains:
        nn=n[mask].sum();rate=stats[mask].sum(0)/nn;baseline=old[mask].sum(0)/nn
        require=baseline.copy()
        if name=='global_with_install_margin':require[0]+=.0005
        ranking=[]
        for j,(anchor,a,b,c) in enumerate(GRID):
            if anchor!=(name=='v4_install_anchor') or (name=='no_install_shift' and a!=0):continue
            violation=float(np.maximum(0.,require-rate[j]).max());size=(1-a)**2+(1-b)**2+(1-c)**2
            ranking.append((violation,-rate[j,4],size,(a,b,c),j))
        bad,_,_,g,j=min(ranking);picks.append({'group':mask,'train_rates':rate[j].tolist(),'v4':baseline.tolist(),'worst_violation':bad,'gains':list(g)})
        gains.append(g)
    if len(gains)==1:gains=gains*3
    return gains,picks

def with_gains(d,pred,bounds,gains,anchor):
    err=d['err'].clone()
    for j,(l,r) in enumerate(band_ranges(bounds)):
        for i in range(l,r,131072):
            sl=slice(i,min(i+131072,r));v=pred[sl,:3].clone()
            v[:,:,:3]*=v.new_tensor(gains[j])[None,:,None]
            if anchor:v[:,0,:3]=d['delta4'][sl,0,:3]
            err[sl,:3]+=v
            err[sl,3]-=v.sum(1)
    return {'err':err}

@torch.inference_mode()
def main():
    dev=torch.device('cuda:0');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    prereg=f.digest(HERE/'design.json')
    previous=json.loads((MODEL/'development_selection.json').read_bytes())
    if f.digest(MODEL/'best.pt')!=previous['checkpoint_sha256']:raise ValueError('First round checkpoint changed')
    ck=torch.load(MODEL/'best.pt',weights_only=True,map_location='cpu');net=f.load_model_class(MODEL/'code')(**ck['model_kwargs']);net.load_state_dict(ck['state_dict']);head=net.fixed_head.to(dev).eval()
    levels=previous['thresholds'];tau=torch.tensor(levels,device=dev,dtype=torch.float32).repeat_interleave(3).reshape(1,1,6)
    tr,tb=f.load('train',dev);tp=head_predictions(tr,head)
    stats,old,counts=evaluate_grid(tr,tp,tb,tau.flatten()[0]);print('Training grid complete',flush=True)
    del tr,tp
    dv,db=f.load('development',dev);vp=head_predictions(dv,head)
    fits={};methods={k:previous['methods'][k] for k in ('refinement_off','v4',previous['chosen'])}
    controls=[methods[k] for k in ('refinement_off','v4')];eligible=[];fit_checks={}
    for name in NAMES:
        gains,picks=select_grid(name,stats,old,counts);fits[name]=picks
        anchor=(name=='v4_install_anchor');p=with_gains(dv,vp,db,gains,anchor);methods[name]=f.evaluator(p,db,tau,None,1);del p
        cks=dict(ck);state=dict(ck['state_dict']);state['position_gains']=torch.tensor(gains);state['install_anchor_v4']=torch.tensor(anchor);cks['state_dict']=state
        cks['fixed_threshold_constrained']={'name':name,'design':prereg,'gains':gains}
        torch.save(cks,HERE/'candidates'/(name+'.pt'))
        v=methods[name];solo=np.array(v['source_individual_hits'])[0];leg=np.array(controls[1]['source_individual_hits'])[0]
        j0=np.array(controls[0]['domain_joint']);j4=np.array(controls[1]['domain_joint']);j=np.array(v['domain_joint'])
        rule={'individual_position':(solo>=leg).tolist(),'both_domains':(j>=j4).tolist(),'vs_off_position':bool(j[0]>=j0[0]),'vs_both_primary':bool(j.mean()>=max(j0.mean(),j4.mean()))}
        fit_checks[name]=rule
        if all(np.all(val) for val in rule.values()):eligible.append((-j[0],-j.mean(),name))
        print(name,picks,np.round(solo,7),j,rule,flush=True)
    best=min(eligible)[2] if eligible else None
    if best:
        import shutil
        shutil.copyfile(HERE/'candidates'/(best+'.pt'),HERE/'best.pt')
    f.atomic(HERE/'selection.json',{'round':'second development round, stricter position-source constraints','chosen':best,'eligible':[r[2] for r in sorted(eligible)],'guardrails':fit_checks,
      'checkpoint_sha256':f.digest(HERE/'best.pt') if best else None,'train_records':int(sum(counts)//3),'train_installations':3013,'development_installations':433,
      'development_query_budget_pairs':f.N['development'],'thresholds':levels,'primary_round_sha256':previous['checkpoint_sha256'],'frozen_plan_sha256':prereg,'fitting_program_sha256':f.digest(__file__),
      'train_fits':fits,'methods':methods,'source_order':['installation','joint','payload','unknown'],'domain_order':['position','orientation']})
    print('Frozen constrained model',best,flush=True)
if __name__=='__main__':main()
