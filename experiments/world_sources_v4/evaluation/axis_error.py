"""Audit component cancellation along each workcell axis with immutable query/support roles."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import episodes, open_world
from experiments.world_sources_v4.data.world_data import inventory, scene_ids
from inference.predict import load_model_class

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(key, model, query, support_cache):
    return model(query, support_cache=support_cache)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--code',type=Path,required=True)
    p.add_argument('--tag',required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    ck=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    model=load_model_class(args.code.resolve())(**ck['model_kwargs'])
    model.load_state_dict(ck['state_dict'])
    model.eval()
    raw=inventory()
    ids=sorted(scene_ids('development'))
    first={}
    for sid in ids:
        first.setdefault(raw[sid]['robot_model'],sid)
    total_errors=[]; source_errors=[]
    for name,sid in sorted(first.items()):
        scene=open_world(sid,expected_split='development')
        for ep in episodes(scene,64,34721,profile='position_only',layout='spread'):
            # Equal-weight balanced diagnostic sample, two query folds per installation.
            ix=ep.query_rows[:128]
            inputs=ep.task(ix)['inputs']
            truth=ep.numeric(ix)[1]
            with torch.inference_mode():
                pred=model(inputs)
            d=pred['parts'].double().numpy()[:,:,:3]-truth['source_position_mean_mm']
            t=pred['total'].double().numpy()[:,:3]-truth['total_position_mean_mm']
            total_errors.append(t);source_errors.append(d)
    T=np.concatenate(total_errors);D=np.concatenate(source_errors)
    discrepancy=np.max(np.abs(D.sum(1)-T))
    if discrepancy>5e-5:raise ValueError('nonclosed residual')
    active=np.abs(T)>1e-5
    largest=np.max(np.abs(D),1)
    if np.any((largest+.000005<.25*np.abs(T))&active):raise ValueError('triangle inequality')
    cases=np.abs(D)<=.2*np.abs(T)[:,None,:]
    cancellation=np.sum(np.abs(D),1)-np.abs(T)
    out={'checkpoint_sha256':digest(args.checkpoint),'split':'development diagnostic: first sorted scene per robot, 128 rows each of two disjoint folds','position_axes':['world_x','world_y','world_z'],'support':64,'profile':'position_only','layout':'spread','scenes':len(first),'query_rows':len(T),'source_order':['installation','joint_offset','payload','unknown'],'max_closure_mm':discrepancy,'total_axis_rmse_mm':np.sqrt(np.mean(T*T,axis=0)).tolist(),'source_by_axis_rmse_mm':np.sqrt(np.mean(D*D,axis=0)).tolist(),'source_below_twenty_percent_fraction_by_axis':cases.mean(0).tolist(),'all_four_below_twenty_percent_count_by_axis':(cases.all(1)&active).sum(0).tolist(),'nonzero_total_axis_count':active.sum(0).tolist(),'median_abs_residuals_lost_to_cancellation_mm_by_axis':np.median(cancellation,axis=0).tolist()}
    dst=HERE/('axis_'+args.tag+'.json')
    dst.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
if __name__=='__main__':
    main()

