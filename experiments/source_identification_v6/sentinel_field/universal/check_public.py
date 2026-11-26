"""Public-only parity check with renamed/missing asset names, missing mechanical values and hidden support rotation."""
import copy,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from predict_public import run,load_predictor,world,H
from experiments.world_sources_v4.budgets.world_budget import open_world,scene_ids,episodes
from experiments.source_identification_v6.sentinel_field.universal.generic_gate import support_context,proposal

def main():
    torch.set_num_threads(1);net=load_predictor()
    s=open_world(scene_ids('development')[0],'development')
    ep=episodes(s,32,21573,'full','spread')[0];p=ep.task(ep.query_rows[:5])['inputs'];raw=world.interface.prepare(world.world_inputs(p))
    mask,guess=proposal(raw,support_context(raw));out=run(net,p)
    assert mask.all()
    assert np.allclose(guess,np.array([r['contributions']['unknown']['position_mean_mm'] for r in out['query']]),atol=1e-10)
    unnamed=copy.deepcopy(raw);unnamed['scene']['robot_nominal'].pop('robot_model')
    _,blank=proposal(unnamed,support_context(unnamed))
    renamed=copy.deepcopy(raw);renamed['scene']['robot_nominal']['robot_model']='not-in-training'
    _,new=proposal(renamed,support_context(renamed))
    assert np.array_equal(guess,blank) and np.array_equal(guess,new)
    hidden=copy.deepcopy(raw)
    hidden['scene']['joint_compliance_rad_per_nm']={'value':None,'observed_mask':0}
    baseline=net.predict(hidden);new=run(net,hidden)
    assert new['query']==baseline['query'] and new['completion']==baseline['completion']
    shifted=copy.deepcopy(raw);tag=shifted['query'][0]['load_group']
    # A fresh private query token with unobserved mass/COM must fall back independently of other queries.
    shifted['load_groups']['check_missing']={'mass_kg':dict(value=None,observed_mask=0),'com_flange_mm':dict(value=None,observed_mask=0)}
    shifted['query'][0]['load_group']='check_missing'
    flags,_=proposal(shifted,support_context(shifted));assert list(flags)==[False,True,True,True,True]
    q=json.dumps({'status':'passed','without_model_name_exact':True,'invented_model_name_exact':True,'fallback_query_and_completion_exact':True,'partially_visible_query_group_gate':flags.tolist(),'public_query_count':len(out['query'])},indent=2)
    (H/'public_checks.json').write_text(q+'\n');print(q)
if __name__=='__main__':main()
