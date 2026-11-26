"""Quantify the residual-closure bound on source-correct additive world-frame metrics."""
from pathlib import Path
import hashlib
import json
import sys
from collections import defaultdict
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREV=ROOT/'experiments/source_refinement_v3'
FULL=ROOT/'experiments/full_coverage_v2'
sys.path[:0]=[str(ROOT),str(FULL)]
from data.full_coverage import open_scene,scene_ids
from inference.predict import load_model_class

def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def vec_rmse(a):
    return np.sqrt(np.square(a).sum(axis=-1).mean(axis=0))
def main():
    decision=read(PREV/'selection/locked.json')
    ck=ROOT/decision['checkpoint']
    if digest(ck)!=decision['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    stored=torch.load(ck,weights_only=True,map_location='cpu')
    model=load_model_class(ROOT/decision['code_dir'])(**stored['model_kwargs'])
    model.load_state_dict(stored['state_dict']);model.eval();torch.set_num_threads(1)
    per_robot={}
    for sid in sorted(scene_ids('development')):
        scene=open_scene(sid,'scene',expected_split='development')
        if scene.model in per_robot:continue
        ep=scene.episodes(16,4219,'mixed',support_poses=8)[0]
        ids=ep.query_rows[:32];task=ep.task(ids);u=task['inputs'];_,y,_=ep.numeric(ids)
        if u['scene']['coordinate_system']['output_frame']!='scene':raise ValueError('non-world input')
        with torch.inference_mode():
            results=model(u)
            pp=results['parts'].double().numpy()[:,:,:3]
            tt=results['total'].double().numpy()[:,:3]
            # Equality after rerendering the same nominal geometry under an arbitrary model ID.
            from copy import deepcopy
            renamed=deepcopy(u);renamed['scene']['robot_nominal']['robot_model']='anonymous'
            alias=model(renamed)
        src=y['source_position_mean_mm'];total=y['total_position_mean_mm']
        errors=pp-src;et=tt-total
        mismatch=float(np.abs(errors.sum(1)-et).max())
        oracle=et[:,None,:]/4
        assert mismatch<5e-5
        assert float(vec_rmse(errors).sum())+1e-5>=float(vec_rmse(et))
        assert np.isclose(vec_rmse(oracle)[0]*4,vec_rmse(et))
        per_robot[scene.model]=dict(sid=sid,queries=len(ids),true_closure=float(np.abs(src.sum(1)-total).max()),
            residual_closure=mismatch,rms_total=float(vec_rmse(et)),rms_sources=vec_rmse(errors).tolist(),
            rename_delta=max(float((alias[k]-results[k]).abs().max()) for k in ('total','parts')))
    prior=PREV/'standard_replay'/decision['candidate']/'test_site_scene/finished.json'
    archived=read(prior);ref=archived['model_macro']
    out=dict(frame='fixed world named scene',scope='same conditional-mean targets and common position-vector RMSE weights',
             historical_world=dict(records=archived['rows'],scenes=archived['installations'],models=archived['models'],source_sha256=digest(prior),
             total_mm=ref['total_mm'],sources_mm=ref['source_mm'],raw_total_signal_mm=ref['total_signal_mm'],
             requested_per_source_max_mm=.2*ref['total_mm'],unavoidable_largest_source_min_mm=.25*ref['total_mm']),
             fresh_checks=per_robot,checked_models=len(per_robot),checked_rows=sum(x['queries'] for x in per_robot.values()),
             max_residual_closure_mm=max(x['residual_closure'] for x in per_robot.values()),
             max_true_closure_mm=max(x['true_closure'] for x in per_robot.values()),max_rename_change=max(x['rename_delta'] for x in per_robot.values()),
             theorem="For e_i=pred_i-truth_i and e_total=sum(e_i), Minkowski's inequality gives RMS(e_total)<=sum_i RMS(e_i)<=4 max_i RMS(e_i). This persists after a common nonnegative weighted macro average. The ideal 25% split needs access to source truths and is not a deployable estimator.",
             checkpoint_sha256=digest(ck))
    (HERE/'feasibility.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:out[k] for k in ('checked_models','checked_rows','max_residual_closure_mm','max_true_closure_mm','max_rename_change')},flush=True)
if __name__=='__main__':main()
