"""Score a genuine direct set-to-total comparator on identical locked development queries."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import torch
from env_check import environment
from real_data import ROBOTS,BUDGETS,SEEDS,BASE,frozen_manifest,metrics,read_records,task_input
from score_frozen import load_model,digest
def save(checkpoint,model_dir,output):
    if output.exists():raise FileExistsError(output)
    net=load_model(model_dir,checkpoint)
    if not getattr(net,'total_only',False):raise ValueError('Use the decomposition scorer for a component model')
    torch.set_num_threads(2);output.mkdir(parents=True)
    (output/'config.json').write_text(json.dumps({'runtime':environment(),'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':digest(checkpoint),'model_bundle':{p.name:digest(p) for p in sorted(model_dir.glob('*.py'))},'evaluation_sha256':digest(__file__),'scope':'development only; direct total comparator has no decomposition head'},indent=1)+'\n')
    raw=read_records();m=frozen_manifest(); summary={}
    for robot in ROBOTS:
        summary[robot]={};ids=m[robot]['partitions']['development'];y=np.array([raw[robot][i]['y'] for i in ids])
        for n in BUDGETS:
            measures=[]
            for seed in SEEDS:
                u=task_input(robot,m[robot]['support_order'][str(seed)][:n],ids,raw[robot])
                with torch.no_grad():a=net(u)['total'].numpy()
                yp=a[:,:3]; measures.append(metrics(y,yp))
                if not np.isfinite(yp).all():raise ValueError(robot)
                np.savez_compressed(output/f'{robot}_n{n}_s{seed}.npz',ids=np.array(ids),truth=y,pred=yp,total=a)
            summary[robot][str(n)]={k:np.mean([x[k] for x in measures],axis=0).tolist() for k in measures[0]}
    (output/'summary.json').write_text(json.dumps(summary,indent=1)+'\n')
    print({r:summary[r]['64']['macro_mae'] for r in ROBOTS},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();save(a.checkpoint,a.model_dir,a.output)
