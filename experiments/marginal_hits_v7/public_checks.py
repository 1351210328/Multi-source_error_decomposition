"""Exercise the normal world-frame inference interface with visible and missing measurements."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path.insert(0,str(R))
from experiments.marginal_hits_v7.predict_world import load_predictor
from experiments.world_sources_v4.predict_world import predict
from experiments.world_sources_v4.model.collect import schedule
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes
from inference.predict import FrozenScenePredictor
V=R/'experiments/source_identification_v6/mechanics/load_gate'
def main():
    torch.set_num_threads(1);base=FrozenScenePredictor(V/'best.pt');new=load_predictor();rows=[]
    for p in ['full','orientation_hidden','load_hidden','mixed','scene_hidden','position_only']:
        role,sid,_,prof,layout=next(s for s in schedule('development') if s[3]==p)
        sc=open_world(sid,role)
        for b in (8,64,256):
            ep=episodes(sc,b,21573,profile=prof,layout=layout)[0];ix=ep.query_rows[:5];x=ep.task(ix)['inputs']
            old=predict(base,x);res=predict(new,x)
            if not all(o['total']==y['total'] for o,y in zip(old['query'],res['query'])) or res['output_frame']!='world':raise ArithmeticError((p,b,'public total or frame'))
            closure=0.
            for q in res['query']:
                pred=[o['position_mean_mm'] for o in q['contributions'].values()]
                closure=max(closure,np.abs(np.sum(pred,axis=0)-q['total']['position_mean_mm']).max())
            if len(res['query'])!=len(ix) or closure>5e-5:raise ArithmeticError((p,b,'public outputs'))
            rows.append(dict(profile=p,budget=b,public_world=True,frozen_total=True,query=len(ix),closure=float(closure)))
    public=dict(x);public['scene']=dict(x['scene']);public['scene']['coordinate_system']=dict(x['scene']['coordinate_system'],output_frame='base')
    try:predict(new,public)
    except ValueError:pass
    else:raise ArithmeticError('Unregistered base frame accepted')
    doc=dict(cases=rows,source='Published predict_world entrypoint',base_frame_rejected=True)
    (H/'evaluation/public_checks.json').write_text(json.dumps(doc,indent=2)+'\n');print('Passed',len(rows),flush=True)
if __name__=='__main__':main()

