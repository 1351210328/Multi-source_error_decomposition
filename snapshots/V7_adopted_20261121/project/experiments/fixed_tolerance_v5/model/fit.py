"""Fixed-tolerance training and development selection without opening calibration/test data."""
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from extract import HERE,ROOT,OLD,init,atomic,digest
from inference.predict import load_model_class

N={'train':6024995,'development':6*865685}
SHAPE={'err':(4,6),'delta4':(4,6),'bank':(3,6,6),'ctx':(15,)}
BS=16384
C=('*',)
def load(role,device):
    files=sorted((HERE/'cache'/role).glob('*.npz'),key=lambda p:(int(p.stem.split('_')[-1]),p.stem))
    if len(files)!=(3013 if role=='train' else 433*6):raise ValueError(f'Incomplete {role} cache {len(files)}')
    # Copy each contiguous chunk once. Data fit in GPU memory; no worker reads unseen roles.
    host={k:np.empty((N[role],*v),dtype='float32') for k,v in SHAPE.items()}
    offset=0;bounds={};install=defaultdict(set)
    for p in files:
        with np.load(p,allow_pickle=False) as z:
            budget=int(z['budget']);sid=str(z['scene']);n=len(z['row'])
            if sid in install[budget]:raise ValueError('Repeated installation')
            install[budget].add(sid);l=offset;r=l+n
            for k in host:host[k][l:r]=z[k]
            if budget not in bounds:bounds[budget]=[l,r]
            else:bounds[budget][1]=r
            offset=r
    if offset!=N[role] or (role=='development' and any(len(v)!=433 for v in install.values())):raise ValueError('Records missing')
    ret={}
    for k in list(host):ret[k]=torch.from_numpy(host.pop(k)).to(device)
    return ret,bounds

def loss(e,correction,tau,weight):
    z=e/tau
    # Soft maximum converges to the worst of the four absolute errors on a query axis.
    a=torch.sqrt(z.square()+1e-6)
    worst=.12*(torch.logsumexp(a/.12,dim=1)-math.log(4))
    miss=torch.sigmoid((worst-1)/.23)
    soft=miss.mean()
    tail=torch.log1p(z.square()).mean()
    shrink=torch.log1p((correction/tau).square()).mean()
    return soft+weight*tail+.005*shrink

def evaluator(data,bounds,tau,head,mode):
    rho=tau.flatten()
    rows={}
    with torch.inference_mode():
        for budget,(start,end) in bounds.items():
            sumsq=torch.zeros((4,6),dtype=torch.float64,device=tau.device)
            single=torch.zeros_like(sumsq);joint=torch.zeros(6,dtype=torch.float64,device=tau.device)
            all6=0.;all3=torch.zeros(2,dtype=torch.float64,device=tau.device)
            for s in range(start,end,BS):
                sl=slice(s,min(s+BS,end));err=data['err'][sl]
                if mode==0:err=err+head(data['bank'][sl],data['ctx'][sl])
                elif mode==2:err=err+data['delta4'][sl]
                hit=err.abs()<=rho;ok=hit.all(1)
                single+=hit.sum(0);joint+=ok.sum(0);sumsq+=torch.sum(err.square(),dim=0,dtype=torch.float64)
                all6+=float(ok.all(1).sum());all3+=ok.reshape(-1,2,3).all(2).sum(0)
            n=end-start
            rows[str(budget)]={'n':n,'single_axis':(single/n).cpu().numpy(),'joint_axis':(joint/n).cpu().numpy(),
                'source_mse_axis':(sumsq/n).cpu().numpy(),'joint_all_3d':(all3/n).cpu().numpy(),'joint_all_6d':all6/n}
    avg={k:np.mean([v[k] for v in rows.values()],axis=0) for k in ('single_axis','joint_axis','source_mse_axis','joint_all_3d','joint_all_6d')}
    single=avg['single_axis'].reshape(4,2,3).mean(2).T
    joint=avg['joint_axis'].reshape(2,3).mean(1)
    rms=np.sqrt(avg['source_mse_axis'].reshape(4,2,3).sum(2)).T
    return {'primary_joint':float(joint.mean()),'domain_joint':joint.tolist(),'source_individual_hits':single.tolist(),
        'vector_rmse':rms.tolist(),'joint_all_3d':avg['joint_all_3d'].tolist(),'joint_all_6d':float(avg['joint_all_6d']),
        'by_budget':{b:{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in rec.items()} for b,rec in rows.items()}}

def make_ck(head,mode,name):
    ck=torch.load(OLD,weights_only=True,map_location='cpu')
    ck['state_dict']['fixed_mode']=torch.tensor(mode,dtype=torch.long)
    for k,v in head.state_dict().items():ck['state_dict']['fixed_head.'+k]=v.detach().cpu()
    ck['fixed_threshold_refinement']={'name':name,'world_only':True,'design':digest(HERE/'prespecification.json')}
    return ck

def main():
    if Path(sys.executable).parent.parent.name!='genshin':raise RuntimeError('Use genshin')
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2);torch.manual_seed(5179);torch.backends.cuda.matmul.allow_tf32=False
    threshold_path=HERE.parent/'threshold/locked_thresholds.json';threshold=json.loads(threshold_path.read_bytes())
    levels=[threshold['position_threshold_mm'],threshold['orientation_threshold_deg']]
    tau=torch.tensor(levels,device=device,dtype=torch.float32).repeat_interleave(3).reshape(1,1,6)
    cls=load_model_class(HERE/'code');headtype=cls.forward.__globals__['AllocationHead']
    if not (HERE/'features_complete.json').exists():raise RuntimeError('Incomplete feature generation')
    data,bounds=load('train',device);dv,db=load('development',device);print('Loaded data',flush=True)
    methods={}
    for mode,name in ((1,'refinement_off'),(2,'v4')):
        methods[name]=evaluator(dv,db,tau,None,mode)
    for weight in (.10,.35):
        torch.manual_seed(5179)
        head=headtype().to(device);opt=torch.optim.AdamW(head.parameters(),.002,weight_decay=.001)
        rng=torch.Generator(device=device);rng.manual_seed(5179)
        for epoch in range(1,17):
            start=time.monotonic()
            lr=.0002+.0018*(1+math.cos(math.pi*(epoch-1)/15))*.5
            for g in opt.param_groups:g['lr']=lr
            order=torch.randperm(N['train'],device=device,generator=rng);total_loss=torch.zeros((),device=device)
            for idx in order.split(BS):
                step=head(data['bank'][idx],data['ctx'][idx])
                l=loss(data['err'][idx]+step,step,tau,weight)
                opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
                opt.step();total_loss+=l.detach()*len(idx)
            print(weight,epoch,float(total_loss/N['train']),round(time.monotonic()-start,2),flush=True)
            if epoch in (3,8,16):
                name=f'joint_w{int(100*weight):02d}_e{epoch:02d}'
                torch.save(make_ck(head,0,name),HERE/'candidates'/(name+'.pt'))
                methods[name]=evaluator(dv,db,tau,head,0)
                print(name,methods[name]['domain_joint'],flush=True)
    filters={};eligible=[]
    controls=[methods[k] for k in ('refinement_off','v4')]
    strong_joint=np.max([v['domain_joint'] for v in controls],axis=0)
    strong_source=np.max([v['source_individual_hits'] for v in controls],axis=0)
    small=np.min([v['vector_rmse'] for v in controls],axis=0);rms_limit=1.01*small+.05*np.array(levels)[:,None]
    base_score=max(v['primary_joint'] for v in controls)
    for name,v in methods.items():
        if name in ('v4','refinement_off'):continue
        q={'domain':(np.array(v['domain_joint'])>=strong_joint-.002).tolist(),
           'individual':(np.array(v['source_individual_hits'])>=strong_source-.010).tolist(),
           'rmse':(np.array(v['vector_rmse'])<=rms_limit).tolist(),'primary':v['primary_joint']>base_score}
        filters[name]=q
        if all(np.all(x) for x in q.values()):eligible.append((-v['primary_joint'],float(np.max(v['vector_rmse']/small)),name))
    rank=sorted((-v['primary_joint'],k) for k,v in methods.items() if k not in ('v4','refinement_off'))
    exploratory=rank[0][1];selected=min(eligible)[2] if eligible else 'v4'
    if selected=='v4':
        torch.save(make_ck(headtype(),2,'v4'),HERE/'best.pt')
    else:
        import shutil
        shutil.copyfile(HERE/'candidates'/(selected+'.pt'),HERE/'best.pt')
    rec={'thresholds':levels,'chosen':selected,'exploratory':exploratory,'reg':digest(HERE/'prespecification.json'),
         'feature_protocol':digest(HERE/'feature_protocol.json'),'threshold_hash':digest(threshold_path),'fit_code':digest(__file__),
         'train_rows':N['train'],'train_installations':3013,'dev_installations':433,'dev_record_budget_repeats':N['development'],
         'methods':methods,'eligible':sorted(v[2] for v in eligible),'filters':filters,'checkpoint_sha256':digest(HERE/'best.pt'),
         'source_ci_order':['position','orientation'],'source_order':['installation','joint','payload','unknown'],'exploratory_sha256':digest(HERE/'candidates'/(exploratory+'.pt'))}
    atomic(HERE/'development_selection.json',rec);print('Frozen',selected,exploratory,flush=True)
if __name__=='__main__':main()
