"""E3 auxiliary comparisons: randomized or virtual initialization, same support-only update budget."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import torch
from env_check import environment
from real_data import ROBOTS,BUDGETS,SEEDS,frozen_manifest,metrics,read_records,task_input
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v003'))
from score_frozen import load_model,digest
def execute(directory,checkpoint,model_dir,steps,robots,budgets):
    if directory.exists():raise FileExistsError(directory)
    directory.mkdir(parents=True)
    torch.set_num_threads(2)
    template=load_model(model_dir,checkpoint); klass=type(template);raw=read_records();m=frozen_manifest()
    ctor_kwargs=torch.load(checkpoint,map_location='cpu',weights_only=False).get('model_kwargs',{})
    cfg={'model_kwargs':ctor_kwargs,'split':'development','update_budget':steps,'environment':environment(),'candidate':str(checkpoint.resolve()),'checkpoint_sha256':digest(checkpoint),'model_bundle':{p.name:digest(p) for p in sorted(model_dir.glob('*.py'))},'site_loss':'SmoothL1 measured 3D position only, beta=.25 mm','inner_split':'hold 25% of unique support pose groups each step, choose at least 1; all labelled outer development queries exclusive to evaluation','learning_rate':.0001,'gradient_clipping':1.,'selection':'last step, no site calibration/test tuning','seed_list':list(SEEDS),'trainable':'all neural parameters','compared_initializations':['scratch_conditional','virtual_finetuned'],'source_sha256':digest(__file__)}
    (directory/'config.json').write_text(json.dumps(cfg,indent=1)+'\n')
    for robot in robots:
        rows=raw[robot]; group=m[robot]['group_id']; ids=m[robot]['partitions']['development']; truth=np.array([rows[i]['y'] for i in ids])
        for n in budgets:
            for seed in SEEDS:
                support=m[robot]['support_order'][str(seed)][:n]
                groups=np.array([group[k] for k in support]); ug=np.unique(groups)
                rng=np.random.default_rng(seed)
                inner=[]
                for step in range(steps):
                    held=set(rng.permutation(ug)[:max(1,int(np.ceil(len(ug)/4)))])
                    ctx=[k for k in support if group[k] not in held]; hold=[k for k in support if group[k] in held]
                    inner.append((ctx,hold))
                for mode in ('scratch_conditional','virtual_finetuned'):
                    start=time.monotonic(); torch.manual_seed(seed)
                    net=klass(**ctor_kwargs);net.train()
                    if mode=='virtual_finetuned':net.load_state_dict(template.state_dict())
                    opt=torch.optim.AdamW(net.parameters(),lr=.0001)
                    losses=[]
                    for ctx,hold in inner:
                        inp=task_input(robot,ctx,hold,rows);pred=net(inp)['total'][:,:3]
                        site_y=pred.new_tensor(np.stack([rows[k]['y'] for k in hold]));loss=torch.nn.functional.smooth_l1_loss(pred,site_y,beta=.25)
                        opt.zero_grad();loss.backward()
                        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                        opt.step();losses.append([float(loss.detach()),float(norm)])
                    net.eval()
                    with torch.no_grad():estimate=net(task_input(robot,support,ids,rows))['total'][:,:3].numpy()
                    des=directory/mode;des.mkdir(exist_ok=True)
                    name=f'{robot}_n{n}_s{seed}'; np.savez_compressed(des/f'{name}.npz',ids=np.array(ids),truth=truth,pred=estimate)
                    desc=des/name;desc.mkdir();torch.save(net.state_dict(),desc/'weights.pt')
                    (desc/'training.json').write_text(json.dumps({'site_seed':seed,'outer_support_ids':support,'inner_hold_groups':[[group[k] for k in h] for _,h in inner],'elapsed_s':time.monotonic()-start,'loss_and_gradient':losses,'development_metrics':metrics(truth,estimate)},indent=1)+'\n')
    (directory/'finished.json').write_text('{"split":"development","complete":true}\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=12);p.add_argument('--robots',nargs='+',choices=ROBOTS,default=list(ROBOTS));p.add_argument('--budgets',nargs='+',type=int,default=list(BUDGETS))
    a=p.parse_args();execute(a.output,a.checkpoint,a.model_dir,a.steps,a.robots,a.budgets)
