"""Verify the selected checkpoint through its world-only public inference entry point."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4 import predict_world as w
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes
from experiments.world_sources_v4.data.world_data import scene_ids

def main():
    torch.set_num_threads(1)
    pred=w.get_predictor()
    ep=episodes(open_world(sorted(scene_ids('development'))[0]),16,55919,profile='position_only',layout='spread')[0]
    raw=ep.task(ep.query_rows[:10])['inputs']
    u=deepcopy(raw);u['scene']['coordinate_system']['output_frame']='world'
    assert all(r['actual_orientation_wxyz']['observed_mask']==0 for r in u['support'])
    out=w.predict(pred,u)
    assert out['output_frame']=='world'
    same=w.predict(pred,raw)
    assert same==out
    old=w.interface.FrozenScenePredictor(w.OLD/'best.pt',w.OLD/'code')
    reference=w.predict(old,u)
    def values(data):
        return np.array([r['total']['position_mean_mm']+r['total']['orientation_rotvec_deg'] for r in data['query']])
    delta=float(np.abs(values(out)-values(reference)).max())
    assert delta==0
    for field in ('actual_base','robot_base','tool',''):
        invalid=deepcopy(u);invalid['scene']['coordinate_system']['output_frame']=field
        try:w.predict(pred,invalid)
        except ValueError:continue
        raise AssertionError(field)
    for key,field in [('query','command_joint_deg'),('support','total_position_error_mm')]:
        broken=deepcopy(u);del broken[key][0][field]
        try:w.predict(pred,broken)
        except (ValueError,KeyError):continue
        raise AssertionError(field)
    bad=deepcopy(u);bad['query'][0]['target_pose']['orientation_available']=False
    try:w.predict(pred,bad)
    except ValueError:pass
    else:raise AssertionError('missing mandatory nominal orientation')
    doc=dict(world_alias_identical=True,explicit_base_rejected=True,support_measured_orientation_optional=True,
             input_checked_on_one_dev_scene=True,support_records=16,queries=10,total_change_after_world_optimization=delta)
    (HERE/'interface_check.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(doc)
if __name__=='__main__':
    main()

