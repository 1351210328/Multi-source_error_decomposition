"""Public predictor, conservative source sum, fixed total and untouched installation position."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from extract import atomic,digest,OLD,schedule,open_world,episodes,BUDGETS
from inference.predict import FrozenScenePredictor,prepare

def main():
    torch.set_num_threads(1)
    doc=json.loads((HERE/'selection.json').read_bytes())
    net=FrozenScenePredictor(HERE/'best.pt');old=FrozenScenePredictor(OLD);rows=0;close=0.;inst=0.
    assert digest(HERE/'best.pt')==doc['checkpoint_sha256']
    for i,b in enumerate(BUDGETS):
        _,sid,_,p,l=schedule('development')[35*i]
        ep=episodes(open_world(sid,expected_split='development'),b,21573,p,l)[0]
        pub=ep.task(ep.query_rows[:37])['inputs'];ca=net.condition(pub);op=old.condition(pub)
        result=net.predict(pub,ca);direct=net.predict(pub);orig=old.predict(pub,op)
        if result!=direct or result['completion']!=orig['completion']:raise ArithmeticError('Public caching or completion')
        with torch.inference_mode():base=old.model.base_prediction(prepare(pub),support_cache=op)['parts'].double().numpy()
        for j,(r,v) in enumerate(zip(result['query'],orig['query'])):
            if r['total']!=v['total']:raise ArithmeticError('Different public total')
            for k in ('position_mean_mm','orientation_rotvec_deg'):
                values=np.array([s[k] for s in r['contributions'].values()]);close=max(close,float(np.abs(values.sum(0)-r['total'][k]).max()))
            inst=max(inst,float(np.abs(np.asarray(r['contributions']['installation']['position_mean_mm'])-base[j,0,:3]).max()))
            rows+=1
    if close>5e-5 or inst!=0:raise ArithmeticError('Closed or fixed installation regression')
    atomic(HERE/'release_verification.json',{'new_checkpoint':doc['checkpoint_sha256'],'queries':rows,'six_budgets':list(BUDGETS),'public_total_bitwise_v4':True,
        'public_completion_identical':True,'public_cache_uncached_match':True,'source_closure_max_abs':close,'installation_position_delta_relative_to_off':inst})
if __name__=='__main__':main()
