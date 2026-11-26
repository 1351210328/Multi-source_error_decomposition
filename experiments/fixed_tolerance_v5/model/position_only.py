"""Supplementary position-only comparator. No test or calibration data used."""
import json
import math
from pathlib import Path
import numpy as np
import torch
from fit import HERE,OLD,load_model_class,load,evaluator,make_ck,atomic,digest,BS,loss,N

def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(5179)
    device=torch.device('cuda:0')
    doc=json.loads((HERE.parent/'threshold/locked_thresholds.json').read_bytes())
    levels=[doc['position_threshold_mm'],doc['orientation_threshold_deg']]
    tau=torch.tensor(levels,device=device,dtype=torch.float32).repeat_interleave(3).reshape(1,1,6)
    if not (HERE/'features_complete.json').exists():raise RuntimeError('Missing frozen features')
    data,_=load('train',device);dv,bounds=load('development',device)
    cls=load_model_class(HERE/'code');head=cls.forward.__globals__['AllocationHead']().to(device)
    opt=torch.optim.AdamW(head.parameters(),.002,weight_decay=.001)
    rng=torch.Generator(device=device);rng.manual_seed(5179);methods={}
    base=evaluator(dv,bounds,tau,None,1);v4=evaluator(dv,bounds,tau,None,2)
    for epoch in range(1,17):
        lr=.0002+.0018*(1+math.cos(math.pi*(epoch-1)/15))*.5
        for param in opt.param_groups:param['lr']=lr
        perm=torch.randperm(N['train'],device=device,generator=rng)
        for idx in perm.split(BS):
            step=head(data['bank'][idx],data['ctx'][idx])[:,:,:3]
            v=loss(data['err'][idx,:,:3]+step,step,tau[:,:,:3],.10)
            opt.zero_grad(set_to_none=True);v.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.);opt.step()
        print('position only',epoch,flush=True)
        if epoch in (3,8,16):
            name=f'position_only_e{epoch:02d}'
            torch.save(make_ck(head,0,name),HERE/'candidates'/(name+'.pt'))
            methods[name]=evaluator(dv,bounds,tau,head,0)
    ref=np.array(base['vector_rmse'][0]);ordering=sorted((-r['domain_joint'][0],max(np.array(r['vector_rmse'][0])/ref),k) for k,r in methods.items())
    best=ordering[0][2];p=HERE/'candidates'/(best+'.pt')
    atomic(HERE/'position_only_selection.json',{'frozen':best,'sha256':digest(p),'baseline':base,'v4':v4,'methods':methods,
        'rule_sha256':digest(HERE/'position_only_protocol.json'),'thresholds':levels,'role':'supplementary position-priority; primary experiment independent'})
if __name__=='__main__':main()
