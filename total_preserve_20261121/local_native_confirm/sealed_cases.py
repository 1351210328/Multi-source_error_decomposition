"""Identical fixed folds and masks as formal.native for the new independent panel.
Use from the project root only after the participant's estimator/policy has been frozen.
"""
import json
from pathlib import Path
import numpy as np
from rebuild_v7_20261121.training.bridge import episode, make_scene, stable, subsets
ROOT = Path(__file__).resolve().parent
PROFILES=('position_only','mixed','scene_hidden','full','orientation_hidden','load_hidden','onsite_known','onsite_groups')
BUDGETS=(8,16,32,64,128,256)

def records():
    return [json.loads(l) for l in (ROOT/'effective_plan.jsonl').read_bytes().splitlines()]

def load_scene(record):
    sid = record['scene_id']
    meta = json.loads((ROOT/'scenes'/(sid+'.json')).read_bytes())
    model = json.loads((ROOT/'models'/(meta['robot_model']+'.json')).read_bytes())
    with np.load(ROOT/'arrays'/(sid+'.npz')) as package:
        return make_scene(package, meta, model)

def cases(record):
    """Yield public predictor input and independent truth per withheld block; no learned estimator."""
    scene=load_scene(record);sid=record['scene_id']
    for n in BUDGETS:
        for fold,(support,query) in enumerate(subsets(scene,n,stable(sid,'local-native-evaluation'))):
            for profile in PROFILES:
                mask='scene_hidden' if profile.startswith('onsite_') else profile
                public,source_truth=episode(scene,support,query,mask,stable(sid,'local_mask_v1'))
                if profile.startswith('onsite_'):
                    public['angle_mask'].zero_()
                    public['observed'][:,3:]=0
                    if profile=='onsite_groups':
                        for block in ('support','query'):
                            for key in ('kg','kg_mask','com','com_mask'):
                                public[block][key].zero_()
                yield (n,fold,profile),public,source_truth,scene['observation'][query,:3]

