"""Predeclared real development spatial extrapolation; calibration and locked tests excluded."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from env_check import environment
from real_data import BASE,ROBOTS,SEEDS,frozen_manifest,metrics,read_records,task_input
from strong_budget import nested_support_rows
sys.path.insert(0,str(BASE.parent/'v003'))
from score_frozen import load_model,digest
def run(output,checkpoint,model_dir):
    output.mkdir(parents=True)
    torch.set_num_threads(2);raw=read_records();m=frozen_manifest();arr=[];conditions={}
    if checkpoint:
        net=load_model(model_dir,checkpoint)
    else:
        sys.path.insert(0,str(BASE.parent/'v005'))
        from robust_connection import RobustConnectionPrior
        net=RobustConnectionPrior().eval()
    for r in ROBOTS:
        ms=m[r];obs=raw[r];pool=ms['partitions']['pool'];p=np.array([obs[i]['p'] for i in pool])
        axis=int(np.argmax(np.ptp(p,axis=0)));lo,hi=np.quantile(p[:,axis],[2/3,.75])
        eligible={k for k in pool if obs[k]['p'][axis]<=lo}
        queries=[k for k in ms['partitions']['development'] if obs[k]['p'][axis]>=hi]
        conditions[r]={'axis':'xyz'[axis],'eligible_support_pool_n':len(eligible),'support_upper_mm':lo,'query_lower_mm':hi,'dev_pose_groups':len(set(ms['group_id'][k] for k in queries)),'dev_query_records':len(queries)}
        if not queries:continue
        truth=np.array([obs[k]['y'] for k in queries])
        for seed in SEEDS:
            order=[k for k in nested_support_rows(ms,seed) if k in eligible]
            for n in (32,64):
                if len(order)<n:continue
                inp=task_input(r,order[:n],queries,obs)
                with torch.no_grad():
                    if checkpoint:est=net(inp)['total'][:,:3].numpy()
                    else:est=net(inp)['residual_mm'][n:].numpy()
                arr.append({'robot':r,'seed':seed,'budget':n,'metrics':metrics(truth,est)})
                np.savez_compressed(output/f'{r}_n{n}_s{seed}.npz',ids=np.array(queries),support=np.array(order[:n]),truth=truth,pred=est)
    cfg={'rule':'Take coordinate with largest full range in prior training/support pool. Support <=2/3 quantile, outer development queries >=3/4 quantile, both thresholds from training/support pool command coordinates; no test or calibration observations. Reuse nested support ordering.','conditions':conditions,'metrics':arr,'runtime':environment(),'split':'development_spatial','checkpoint_sha256':digest(checkpoint) if checkpoint else None,'evaluation_sha256':digest(__file__)}
    (output/'summary.json').write_text(json.dumps(cfg,indent=1)+'\n')
    print({r:(c['dev_query_records'],round(np.mean([e['metrics']['macro_mae'] for e in arr if e['robot']==r and e['budget']==64]),5)) for r,c in conditions.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--model-dir',type=Path);a=p.parse_args();run(a.output,a.checkpoint,a.model_dir)
