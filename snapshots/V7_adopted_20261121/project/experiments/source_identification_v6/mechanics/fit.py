"""Exact train-location gain search followed by registered six-budget development scoring."""
from itertools import product
import json
import shutil
from pathlib import Path
import sys
import numpy as np
import torch
import collect as c
TOL=.1580035493562464
GRID=list(product((0.,.25,.5,.75,1.),repeat=3))
N={'train':6024995,'development':865685*6}
def load(role,device):
    files=sorted((c.HERE/'cache'/role).glob('*.npz'))
    if len(files)!=(3013 if role=='train' else 433*6):raise ValueError('Incomplete '+role)
    data={k:np.empty((N[role],*shape),dtype=typ) for k,shape,typ in [('err',(4,3),'float32'),('bank',(3,3,2),'float32'),('band',(),'int64'),('budget',(),'int64')]}
    offset=0
    for p in files:
        with np.load(p,allow_pickle=False) as z:
            n=len(z['id']);sl=slice(offset,offset+n)
            for k in ('err','bank','band'):data[k][sl]=z[k]
            data['budget'][sl]=int(z['support']);offset+=n
    if offset!=N[role]:raise ValueError('Number of rows differs')
    return {k:torch.from_numpy(v).to(device) for k,v in data.items()}

def evaluate_training(d):
    stats=np.zeros((4,2,len(GRID),5));refs=np.zeros((4,5));counts=np.zeros(4)
    for b in range(4):
        ids=(d['band']==b).nonzero().flatten()
        counts[b]=len(ids)*3
        g=torch.zeros((2,len(GRID),5),dtype=torch.int64,device=ids.device);r=torch.zeros(5,dtype=torch.int64,device=ids.device)
        for batch in ids.split(131072):
            e=d['err'][batch];data=d['bank'][batch];base=e.abs()<=TOL;r[:4]+=base.sum((0,2));r[4]+=base.all(1).sum()
            for w in range(2):
                x=data[:,:,:,w]
                for j,row in enumerate(GRID):
                    a=x[:,0]*row[0];b1=x[:,1]*row[1];f=x[:,2]*row[2]
                    h=torch.stack(((e[:,0]+a).abs()<=TOL,(e[:,1]+b1).abs()<=TOL,(e[:,2]+f).abs()<=TOL,(e[:,3]-(a+b1+f)).abs()<=TOL),1)
                    g[w,j,:4]+=h.sum((0,2));g[w,j,4]+=h.all(1).sum()
        stats[b]=g.cpu().numpy();refs[b]=r.cpu().numpy()
    return stats,refs,counts

def fit_gains(stats,refs,count,w,grouped):
    bands=[[k] for k in range(4)] if grouped else [[0,1,2,3]]
    gain=np.zeros((4,3,2));log=[]
    for band in bands:
        n=count[band].sum();r=refs[band].sum(0)/n;rates=stats[band,w].sum(0)/n
        ranking=[(float(np.maximum(0,r[:4]-v[:4]).max()),-float(v[4]),sum(row),row,j) for j,(row,v) in enumerate(zip(GRID,rates))]
        violation,h,_,par,j=min(ranking)
        gain[band,:,w]=np.tile(par,(len(band),1))
        log.append({'bands':band,'gain':par,'position_source_hit':rates[j,:4].tolist(),'joint':-h,'worst_fit_violation':violation,'ref':r.tolist()})
    return gain,log

def score(d,arr):
    tab={};g=torch.as_tensor(arr,device=d['err'].device,dtype=torch.float32)
    for n in (8,16,32,64,128,256):
        ids=(d['budget']==n).nonzero().flatten();s=torch.zeros((4,3),dtype=torch.float64,device=ids.device);h=torch.zeros_like(s)
        j=torch.zeros(3,dtype=torch.float64,device=ids.device);whole=0.
        for x in ids.split(131072):
            e=d['err'][x];v=(d['bank'][x]*g[d['band'][x]][:,:,None,:]).sum(-1)
            err=e+torch.cat((v,-v.sum(1,keepdim=True)),1);hit=err.abs()<=TOL;s+=err.square().sum(0,dtype=torch.float64)
            h+=hit.sum(0);j+=hit.all(1).sum(0);whole+=float(hit.all(1).all(1).sum())
        tab[str(n)]={'n':len(ids),'hit_axis':(h/len(ids)).cpu().numpy().tolist(),'joint_axis':(j/len(ids)).cpu().numpy().tolist(),
            'mse_axis':(s/len(ids)).cpu().numpy().tolist(),'joint_xyz':whole/len(ids)}
    def avg(k):return np.mean([v[k] for v in tab.values()],axis=0)
    return {'joint_position':float(avg('joint_axis').mean()),'source_hits':avg('hit_axis').mean(1).tolist(),'source_vector_rms':np.sqrt(avg('mse_axis').sum(1)).tolist(),
        'joint_xyz':float(avg('joint_xyz')),'by_budget':tab}

@torch.inference_mode()
def main():
    if not (c.HERE/'coverage_complete.json').exists():raise RuntimeError('Incomplete coverage')
    torch.set_num_threads(2);device=torch.device('cuda:0');tr=load('train',device)
    stats,orig,count=evaluate_training(tr);del tr
    dv=load('development',device);results={'incumbent':score(dv,np.zeros((4,3,2)))};train={};pars={};cand=[]
    prior_rc=json.loads((c.ROOT/'experiments/fixed_tolerance_v5/model/constrained/selection.json').read_bytes())
    ref=results['incumbent'];off=prior_rc['methods']['refinement_off']['domain_joint'][0]
    if abs(ref['joint_position']-prior_rc['methods'][prior_rc['chosen']]['domain_joint'][0])>2e-6:raise ValueError('Development reference changed')
    chk=torch.load(c.V5,weights_only=True,map_location='cpu')
    for w,tag in enumerate(('moderate','high')):
        for local,label in ((False,'global'),(True,'conditional')):
            a=tag+'_'+label;g,t=fit_gains(stats,orig,count,w,local);train[a]=t;pars[a]=g.tolist()
            result=score(dv,g);results[a]=result
            take=(np.array(result['source_hits'])>=np.array(ref['source_hits'])-.0001).all() and result['joint_position']>max(ref['joint_position'],off) and (np.array(result['source_vector_rms'])<=1.01*np.array(ref['source_vector_rms'])+.05*TOL).all()
            if take:cand.append((-result['joint_position'],a))
            pack=dict(chk);pack['state_dict']=dict(chk['state_dict']);pack['state_dict']['mechanical_gains']=torch.tensor(g,dtype=torch.float32);pack['mechanical_v6']={'name':a,'source':'conditioning from public support and nominal model only'}
            torch.save(pack,c.HERE/'candidates'/(a+'.pt'))
            print(a,result['joint_position'],result['source_hits'],take,flush=True)
    exploratory=max((v['joint_position'],k) for k,v in results.items() if k!='incumbent')[1]
    selected=min(cand)[1] if cand else 'incumbent'
    if cand:shutil.copyfile(c.HERE/'candidates'/(selected+'.pt'),c.HERE/'best.pt')
    else:
        pack=dict(chk);pack['state_dict']=dict(chk['state_dict']);pack['state_dict']['mechanical_gains']=torch.zeros(4,3,2);torch.save(pack,c.HERE/'best.pt')
    c.atomic(c.HERE/'selection.json',{'chosen':selected,'eligible':[v[1] for v in sorted(cand)],'exploratory':exploratory,'weights_sha256':c.digest(c.HERE/'best.pt'),
        'source_code_sha256':c.digest(__file__),'design_sha256':c.digest(c.HERE/'design.json'),'threshold':TOL,'train':{'rows':N['train'],'installations':3013},
        'development':{'rows_with_budget_reuse':N['development'],'installations':433,'distinct_rows':865685},'train_fits':train,'gains':pars,'methods':results,'v5_off_joint_position':off})
    print('Locked',selected,flush=True)
if __name__=='__main__':main()
