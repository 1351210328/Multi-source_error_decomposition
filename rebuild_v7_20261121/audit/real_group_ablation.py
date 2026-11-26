"""Post-release diagnostic of the historical anonymous load tokens, no parameter changes."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rebuild_v7_20261121.training import real_eval as replay
from rebuild_v7_20261121.training.public_api import run_model

ROOT=Path(__file__).resolve().parents[1]
def one(key):
    arm,s=key
    ids=replay.manifest[arm]
    support=ids['support_order'][str(s)][:64];query=ids['partitions']['test']
    public=replay.internal.task_input(arm,support,query,replay.records[arm])
    public['scene']['coordinate_system']['output_frame']='world'
    public['scene'].pop('installation_rotation_wxyz',None)
    for r in public['support']+public['query']:r['load_group_observed']=True
    restored=run_model(replay.net,public)['total'].numpy()[:,:3]
    with np.load(ROOT/'training/real/four'/f'{arm}_n64_s{s}.npz') as a:
        normal=a['total'][:,:3];observed=a['truth']
        assert np.array_equal(a['support'],support) and np.array_equal(a['query'],query)
    return arm,{'seed':s,'published_mae_mm':float(np.abs(normal-observed).mean()),
                'old_group_labels_mae_mm':float(np.abs(restored-observed).mean()),'max_axis_output_change_mm':float(np.abs(normal-restored).max())}
def main():
    risks={}
    with ProcessPoolExecutor(4,initializer=replay.init) as pool:
        for arm,row in pool.map(one,[(a,s) for a in ('UR5','R2700','R3100','R3330') for s in (17,29,41,53,67)]):
            risks.setdefault(arm,[]).append(row)
    vals={}
    for arm,v in risks.items():
        vals[arm]={k:float(np.mean([r[k] for r in v])) for k in ('published_mae_mm','old_group_labels_mae_mm')}
        vals[arm]['max_axis_output_change_mm']=max(r['max_axis_output_change_mm'] for r in v)
    file=ROOT/'audit'/'real_group_ablation.json';file.write_text(json.dumps({'scope':'post-freeze diagnostic; historical anonymous group labels toggled, all geometry, controls, support and queries held fixed; 64 supports and five draws','summary':vals,'cells':risks},indent=2)+'\n')
if __name__=='__main__':main()

