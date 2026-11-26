"""Public interface regression for the locked source-marginal release across all six support budgets."""
import json
import numpy as np
import torch
from extract import HERE,BASE,open_world,episodes,atomic,digest
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import FrozenScenePredictor

def main():
    torch.set_num_threads(1)
    doc=json.loads((HERE/'selection.json').read_bytes());current=FrozenScenePredictor(HERE/doc['selected_checkpoint']);old=FrozenScenePredictor(BASE)
    allrows=schedule('development');checked=0;mx=0.;changed=0;frozen=0.
    for i,b in enumerate((8,16,32,64,128,256)):
        for profile in ('full','mixed','scene_hidden','position_only','load_hidden','orientation_hidden'):
            _,sid,_,pr,l=[r for r in allrows if r[3]==profile][i];sc=open_world(sid,'development')
            ep=episodes(sc,b,21573,pr,l)[0];pub=ep.task(ep.query_rows[:19])['inputs']
            x=current.predict(pub,current.condition(pub));uncached=current.predict(pub);base=old.predict(pub,old.condition(pub))
            if x!=uncached or x['completion']!=base['completion']:raise ArithmeticError('Public predictor completion/cache regression')
            for a,z in zip(x['query'],base['query']):
                checked+=1
                if a['total']!=z['total']:raise ArithmeticError('Frozen total changed')
                for key,vec in a['contributions'].items():
                    if vec['orientation_rotvec_deg']!=z['contributions'][key]['orientation_rotvec_deg']:raise ArithmeticError('Source orientation changed')
                sv=np.array([v['position_mean_mm'] for v in a['contributions'].values()])
                bv=np.array([v['position_mean_mm'] for v in z['contributions'].values()])
                if profile=='full':frozen=max(frozen,float(np.abs(sv-bv).max()))
                changed+=int((sv!=bv).any());mx=max(mx,float(np.abs(sv.sum(0)-np.array(a['total']['position_mean_mm'])).max()))
    if frozen!=0 or mx>5e-5:raise ArithmeticError((frozen,mx))
    atomic(HERE/'public_verification.json',{'selected':doc['selected'],'checkpoint':doc['checkpoint_sha256'],'ordinary_public_prediction_and_caching':True,
        'total_bitwise_identical':True,'all_source_rotations_identical':True,'completion_identical':True,'position_queries':checked,'queries_with_position_source_change':changed,
        'fully_known_source_max_change':frozen,'max_source_sum_roundoff_mm':mx})
if __name__=='__main__':main()
