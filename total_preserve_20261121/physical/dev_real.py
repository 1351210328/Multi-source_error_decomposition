"""Obtain four real development tasks from the pre-existing record and pose split."""
import importlib.util
from pathlib import Path
from functools import lru_cache
import numpy as np
from rebuild_v7_20261121.training.public_api import adapt,released
from rebuild_v7_20261121.training.model import predict
ROOT=Path(__file__).resolve().parents[2]

@lru_cache(None)
def source():
    spec=importlib.util.spec_from_file_location('frozen_protocol',ROOT/'experiments/full_coverage_v2/evaluation/common.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    f=mod.frozen_manifest();records=mod.projected_records(f,'development')
    return mod,f,records

def task(arm,n,seed):
    mod,f,rs=source()
    it=f[arm];s=it['support_order'][str(seed)][:n];q=it['partitions']['development']
    assert not {it['group_id'][k] for k in s}.intersection(it['group_id'][k] for k in q)
    p=mod.task_input(arm,s,q,rs[arm]);p['scene']['coordinate_system']['output_frame']='world';p['scene'].pop('installation_rotation_wxyz',None)
    for row in p['support']+p['query']:row['load_group_observed']=False
    target=np.array([rs[arm][k]['y'] for k in q])
    return adapt(p),target
if __name__=='__main__':
    from scipy.spatial.distance import pdist
    import torch
    for a in source()[1]:
        for n in (8,64):
            p,y=task(a,n,17);s=p['support']
            print(a,n,'joint range',np.round(np.ptp(s['q'].numpy(),0),0),'workspace',np.round(np.ptp(s['xyz'].numpy(),0),2),'attitude',np.round(np.linalg.eigvalsh(s['quat'].numpy().T@s['quat'].numpy()/n),3),'nearest_rot',np.quantile(1-(s['quat']@s['quat'].T).numpy()**2,.9),flush=True)

