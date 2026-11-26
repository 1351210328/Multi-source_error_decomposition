"""Aggregate a physical-training-stage panel across initialization seeds and matched support draws."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
EVAL=HERE.parent
sys.path.insert(0,str(EVAL/'v003'))
from real_data import ROBOTS, BUDGETS, SEEDS as SITESEEDS,frozen_manifest
def collect(stage,model,seeds,out):
    paths={s:EVAL/'v003'/'runs'/f'{stage}_{model}_s{s}_dev' for s in seeds}
    for d in paths.values():
        if not (d/'summary.json').exists():raise RuntimeError('Incomplete '+str(d))
    out.mkdir(parents=True,exist_ok=True);group=frozen_manifest();rows=[]
    for r in ROBOTS:
        ids=group[r]['partitions']['development'];gg=np.unique([group[r]['group_id'][k] for k in ids],return_inverse=True)[1];g=int(gg.max()+1)
        for n in BUDGETS:
            lattice=[];indv=[]
            for train,d in paths.items():
                per=[]
                for s in SITESEEDS:
                    p=np.load(d/f'{r}_n{n}_s{s}.npz');assert list(p['ids'])==ids
                    ma=abs(p['pred']-p['truth']).mean(1)
                    per.append(np.bincount(gg,weights=ma));indv.append({'train_seed':train,'support_seed':s,'macro_mae':float(ma.mean())})
                lattice.append(per)
            a=np.array(lattice);rng=np.random.default_rng(52871);reps=10000
            ts=rng.integers(len(seeds),size=(reps,len(seeds)));ds=rng.integers(len(SITESEEDS),size=(reps,len(SITESEEDS)))
            gf=rng.multinomial(g,np.ones(g)/g,size=reps)
            result=np.empty(reps)
            for start in range(0,reps,256):
                chunk=slice(start,start+256)
                pp=a[ts[chunk,:,None],ds[chunk,None,:]].mean((1,2))
                result[chunk]=np.sum(gf[chunk]*pp,1)/(gf[chunk]@np.bincount(gg))
            by_train={str(s):np.mean([v['macro_mae'] for v in indv if v['train_seed']==s]) for s in seeds}
            rows.append({'robot':r,'budget':n,'n_query_records':len(ids),'n_poses':g,'mean_macro_mae_mm':np.mean(list(by_train.values())),'bootstrap_ci95_mm':np.quantile(result,[.025,.975]).tolist(),'by_training_init':by_train,'seed_cells':indv})
    d={'stage':stage,'model':model,'training_seeds':seeds,'support_seeds':list(SITESEEDS),'split':'development','scope':'Three crossed sources of variation: training initialization, real support sample, and query pose group. One measured installation per robot.','reps':10000,'rows':rows}
    lines=['# 多个虚拟训练初始化的实机开发结果','','每个机器人真实开发集的宏轴 MAE（mm），对虚拟训练初始化和同预算真实支持抽样等权平均。区间按训练初始化、同场景支持集和查询姿态组三维成对重抽，总体均值不会把支持种子当成新的机器人。','','| 支持记录数 | '+' | '.join(ROBOTS)+' |','|---:|---:|---:|---:|---:|']
    for n in BUDGETS:
        vals=[next(x for x in rows if x['robot']==r and x['budget']==n) for r in ROBOTS]
        lines.append('| '+str(n)+' | '+' | '.join(f"{x['mean_macro_mae_mm']:.5f} [{x['bootstrap_ci95_mm'][0]:.4f}, {x['bootstrap_ci95_mm'][1]:.4f}]" for x in vals)+' |')
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    temporary=out/'.summary.json.tmp'
    temporary.write_text(json.dumps(d,indent=1)+'\n')
    temporary.replace(out/'summary.json')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);p.add_argument('--model',required=True);p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--output',type=Path,required=True);q=p.parse_args();collect(q.stage,q.model,q.seeds,q.output)
