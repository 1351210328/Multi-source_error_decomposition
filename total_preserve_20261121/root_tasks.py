"""Frozen real task identities and grouping. Development selection never uses test query observations."""
import importlib.util
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from rebuild_v7_20261121.training import public_api

P=Path(__file__).resolve().parent.parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj
@lru_cache(None)
def backend(part):
    h=module("registered_evaluation",P/"experiments/full_coverage_v2/evaluation/common.py")
    m=h.frozen_manifest()
    return h,m,h.projected_records(m,part)
@lru_cache(None)
def external():
    h=module("kr300_local",P/"experiments/marginal_hits_v7/real_validation/kr300/run.py")
    return h,h.data()
def task(arm,part,budget,seed,mode="local_known"):
    if arm.startswith("KR300"):
        h,db=external();ws=int(arm[-1]);s=np.asarray(h.choose_support(db,ws,budget,seed,mode))
        if part=="test":q=h.query_ids(db,ws,mode)
        else:
            # Split off other development query poses from the support-only pool.
            q=np.flatnonzero((db['roles']=='technical')&(db['ws']==ws))
        assert not set(db['group'][q])&set(db['group'][s]) and np.all(db['ws'][q]==ws)
        pub=h.validate_inputs(db,s,q,mode)
        y=(db['observed']-db['nominal'])[q];g=db['group'][q]
    else:
        h,m,records=backend(part);meta=m[arm]
        s=meta['support_order'][str(seed)][:budget];q=meta['partitions'][part]
        assert not {meta['group_id'][i] for i in s}&{meta['group_id'][i] for i in q}
        pub=h.task_input(arm,s,q,records[arm]);y=np.stack([records[arm][i]['y'] for i in q]);g=None
    pub['scene']['coordinate_system']['output_frame']='world';pub['scene'].pop('installation_rotation_wxyz',None)
    if not arm.startswith('KR300') or mode=='local_unlabelled':
        for row in pub['support']+pub['query']:row['load_group_observed']=False
    return public_api.adapt(pub),y,g
def mae(pred,y,group):
    e=np.abs(pred-y).mean(1)
    if group is None:return float(e.mean())
    _,i=np.unique(group,return_inverse=True)
    return float(np.mean(np.bincount(i,weights=e)/np.bincount(i)))

