"""Quantify the finite-precision change from canonicalization against frozen development predictions."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'evaluation/v003')]
from inference.observability import ordered_inputs
from inference.predict import FrozenScenePredictor
from real_data import ROBOTS,SEEDS,frozen_manifest,read_records,task_input

def run():
    torch.set_num_threads(2)
    raw=read_records()
    registry=frozen_manifest()
    evidence={}
    for model in ('v009','v012'):
        name=f'strict_growth_1200_{model}_s17'
        net=FrozenScenePredictor(ROOT/'runs'/name/'best.pt').model
        baseline=ROOT/'evaluation/v003/runs'/(name+'_dev')
        rows=[]
        with torch.inference_mode():
            for robot in ROBOTS:
                m=registry[robot]
                for s in SEEDS:
                    u=task_input(robot,m['support_order'][str(s)][:64],m['partitions']['development'],raw[robot])
                    pred=net(ordered_inputs(u))
                    reverse=net(ordered_inputs(dict(u,support=list(reversed(u['support'])))))
                    for k in ('total','parts'):
                        assert torch.equal(reverse[k],pred[k])
                    with np.load(baseline/f'{robot}_n64_s{s}.npz') as f:
                        assert list(f['ids'])==m['partitions']['development']
                        pos=pred['total'].numpy()[:,:3]
                        x=float(np.abs(pos-f['truth']).mean())
                        y=float(np.abs(f['pred']-f['truth']).mean())
                        rows.append(dict(robot=robot,support_seed=s,macro_mae_mm=x,raw_mae_mm=y,
                                         position_linf_mm=float(np.abs(pos-f['pred']).max()),
                                         reported_difference_mm=x-y))
        evidence[model]=dict(rows=rows,reversal_identical_all_tensors=True,
                             max_row_axis_difference_mm=max(r['position_linf_mm'] for r in rows),
                             largest_absolute_cell_mae_change_mm=max(abs(r['reported_difference_mm']) for r in rows))
    dest=HERE/'real_ordering_delta.json'
    dest.write_text(json.dumps(evidence,indent=1)+'\n')
    for m,x in evidence.items():
        print(m,x['max_row_axis_difference_mm'],x['largest_absolute_cell_mae_change_mm'])
if __name__=='__main__':
    run()
