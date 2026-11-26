"""Exact nominal structures on all real development sets; audits support order and autograd."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v003'))
from real_data import ROBOTS,BUDGETS,SEEDS,read_records,frozen_manifest,task_input,metrics
from env_check import environment
from robust_connection import RobustConnectionPrior
def main():
    directory=Path(__file__).resolve().parent/'runs'/'initial_affine_prior'
    directory.mkdir()
    net=RobustConnectionPrior()
    torch.set_num_threads(3)
    ds=read_records(); splits=frozen_manifest(); results=[]
    for code in ROBOTS:
        items=ds[code]; m=splits[code]; ids=m['partitions']['development']; y=np.array([items[i]['y'] for i in ids])
        for n in BUDGETS:
            for seed in SEEDS:
                support=m['support_order'][str(seed)][:n]; u=task_input(code,support,ids,items)
                with torch.no_grad():
                    out=net(u);z=out['residual_mm'][n:].numpy();value=metrics(y,z)
                results.append({'robot':code,'budget':n,'seed':seed,'metrics':value})
                np.savez_compressed(directory/f'{code}_n{n}_s{seed}.npz',ids=np.array(ids),truth=y,pred=z)
        if code=='UR5':
            v=dict(u,support=list(reversed(u['support'])))
            out=net(v);loss=(out['residual_mm'][n:]**2).mean();loss.backward()
            perm=float(np.max(np.abs(out['residual_mm'][n:].detach().numpy()-z)))
            grad={k:float(v.grad) for k,v in net.named_parameters()}
            assert perm<1e-5 and all(np.isfinite(list(grad.values())))
    result={'environment':environment(),'scored_split':'development','micro_tests':{'max_support_permutation_error_mm':perm,'end_to_end_gradient_values':grad},'config':{'num_support_irls':net.iterations,'ridge':.0003,'flex_amplitude':.08,'affine_amplitude':.1,'cutoff':.5,'code_sha256':hashlib.sha256(Path(__file__).with_name('robust_connection.py').read_bytes()).hexdigest()},'all':results}
    (directory/'summary.json').write_text(json.dumps(result,indent=1)+'\n')
    for c in ROBOTS:print(c,[round(np.mean([r['metrics']['macro_mae'] for r in results if r['robot']==c and r['budget']==n]),5) for n in BUDGETS])
if __name__=='__main__':main()
