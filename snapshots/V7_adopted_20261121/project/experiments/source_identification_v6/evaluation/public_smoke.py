"""Check shipped world-only JSON prediction against the frozen public reference."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from test_frozen import ROOT,HERE
sys.path.insert(0,str(ROOT))
from experiments.source_identification_v6 import predict_world as new_api
from experiments.fixed_tolerance_v5 import predict_world as reference_api
from experiments.world_sources_v4 import predict_world as old_api
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes
from experiments.world_sources_v4.data.world_data import scene_ids

def run():
    torch.set_num_threads(1)
    old=reference_api.load_predictor();new=new_api.load_predictor()
    s=open_world(sorted(scene_ids('development'))[-1],expected_split='development');checks=[]
    for b in (8,16,32,64,128,256):
        ep=episodes(s,b,42997,profile='position_only',layout='paired')[0]
        raw=ep.task(ep.query_rows[:6])['inputs']
        assert all(r['actual_orientation_wxyz']['observed_mask']==0 for r in raw['support'])
        a=old_api.predict(old,raw);v=new_api.world.predict(new,raw)
        assert v['output_frame']=='world'
        assert [x['total'] for x in a['query']]==[x['total'] for x in v['query']]
        assert v['completion']==a['completion']
        checks.append(b)
    raw['scene']['coordinate_system']['output_frame']='actual_base'
    try:new_api.world.predict(new,raw)
    except ValueError:pass
    else:raise ValueError('accepted actual_base as a fixed workcell datum')
    (HERE/'public_verification.json').write_text(json.dumps(dict(budgets=checks,queries_each=6,total_identical=True,completion_identical=True,support_actual_orientation_optional=True,base_rejected=True)))
if __name__=='__main__':run()

