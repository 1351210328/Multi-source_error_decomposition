"""Verify the strongest trained checkpoint on the public, variable-length support interface."""
import json
import numpy as np
import torch
from extract import HERE,BASE,open_world,episodes,atomic,digest
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import FrozenScenePredictor

def main():
    torch.set_num_threads(1)
    pack=HERE/'research_candidate/best.pt';m=FrozenScenePredictor(pack);old=FrozenScenePredictor(BASE)
    changed=0;rows=0;maximum=0.;protected=0.
    files=schedule('development')
    for i,(profile,n) in enumerate(zip(('full','mixed','scene_hidden','position_only','load_hidden','orientation_hidden'),(8,16,32,64,128,256))):
        _,sid,_,_,l=[r for r in files if r[3]==profile][i]
        e=episodes(open_world(sid,'development'),n,21573,profile,l)[0];pub=e.task(e.query_rows[:43])['inputs']
        b=old.predict(pub,old.condition(pub));v=m.predict(pub,m.condition(pub))
        if m.predict(pub)!=v or b['completion']!=v['completion']:raise ArithmeticError('Public completion/cached forward mismatch')
        for a,z in zip(v['query'],b['query']):
            rows+=1
            if a['total']!=z['total']:raise ArithmeticError('Frozen public total differs')
            if any(p['orientation_rotvec_deg']!=z['contributions'][k]['orientation_rotvec_deg'] for k,p in a['contributions'].items()):raise ArithmeticError('Source orientation differs')
            sa=np.array([p['position_mean_mm'] for p in a['contributions'].values()]);sz=np.array([p['position_mean_mm'] for p in z['contributions'].values()])
            changed+=int((sa!=sz).any());maximum=max(maximum,float(np.abs(sa.sum(0)-a['total']['position_mean_mm']).max()))
            if profile=='full':protected=max(protected,float(np.abs(sa-sz).max()))
    if maximum>5e-5 or protected!=0:raise ArithmeticError((maximum,protected))
    atomic(HERE/'research_candidate/public_check.json',{'sha256':digest(pack),'queries':rows,'changed_decompositions':changed,'cached_and_direct_identical':True,
      'total_and_source_orientation_and_completion_identical_to_v6':True,'fully_known_position_source_change':protected,'closure_max_mm':maximum})
if __name__=='__main__':main()
