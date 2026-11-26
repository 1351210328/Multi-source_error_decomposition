"""Average five independently initialized GTPN predictions within each real support draw."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from env_check import environment
from real_data import BASE,ROBOTS,SEEDS,metrics
def prediction_paths(robot,sup):
    primary=BASE.parent/'v003'/'runs'/(f'gtpn_64_seed_{sup}' if robot=='UR5' else f'gtpn_{robot}_64_seed_{sup}')
    return {str(s):primary if s==sup else BASE/'runs'/f'{robot}_n64_support{sup}_init{s}' for s in SEEDS}
def ensemble(devout,robots):
    devout.mkdir(parents=True)
    rows=[]
    for robot in robots:
        for sup in SEEDS:
            preds=[];hashes={};support=None;ids=None;truth=None
            for s,d in prediction_paths(robot,sup).items():
                cfg=json.loads((d/'config.json').read_text());dat=np.load(d/'development.npz')
                if ids is None:
                    ids=dat['ids'];truth=dat['truth'];support=cfg['support_ids']
                if not np.array_equal(ids,dat['ids']) or not np.array_equal(truth,dat['truth']) or cfg['support_ids']!=support:raise RuntimeError('Unpaired ensemble members')
                if cfg['seed']!=int(s):raise RuntimeError('Wrong model initialization')
                preds.append(dat['pred']);hashes[s]=hashlib.sha256((d/'weights.pt').read_bytes()).hexdigest()
            avg=np.mean(np.stack(preds),axis=0);np.savez_compressed(devout/f'{robot}_n64_s{sup}.npz',ids=ids,truth=truth,pred=avg)
            rows.append({'robot':robot,'support_seed':sup,'budget':64,'ensemble_member_sha256':hashes,'member_initializations':list(SEEDS),'metrics':metrics(truth,avg)})
    result={'split':'development','environment':environment(),'records':rows,'mean_macro_mae_mm':{r:np.mean([x['metrics']['macro_mae'] for x in rows if x['robot']==r]) for r in robots}}
    (devout/'ensemble_summary.json').write_text(json.dumps(result,indent=1)+'\n');print(result['mean_macro_mae_mm'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--robots',nargs='+',choices=ROBOTS,default=list(ROBOTS));p.add_argument('--output',type=Path,required=True);a=p.parse_args();ensemble(a.output,a.robots)
