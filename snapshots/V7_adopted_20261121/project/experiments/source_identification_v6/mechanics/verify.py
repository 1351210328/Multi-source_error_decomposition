"""Public forward check, both missing-load and non-applicable conditions."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import collect as c
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import FrozenScenePredictor

def main():
    torch.set_num_threads(1);d=c.HERE
    old=FrozenScenePredictor(c.V5)
    models={k:FrozenScenePredictor(p) for k,p in [('mechanics',d/'best.pt'),('load_gate',d/'load_gate/best.pt')]}
    r={k:dict(queries=0,total_exact=True,angular_parts_exact=True,completion_exact=True,cache_equal=True,closure=0.,unchanged_outside_gate=True,applicable_queries=0) for k in models}
    tasks=schedule('development')
    for i,n in enumerate((8,16,32,64,128,256)):
        for pr in ('load_hidden','scene_hidden','full','position_only'):
            _,sid,_,_,layout=[z for z in tasks if z[3]==pr][i];sc=c.open_world(sid,'development');ep=c.episodes(sc,n,21573,pr,layout)[0]
            pub=ep.task(ep.query_rows[:19])['inputs'];orig=old.predict(pub,old.condition(pub))
            for k,m in models.items():
                rr=r[k];out=m.predict(pub,m.condition(pub));direct=m.predict(pub);rr['cache_equal'] &= out==direct;rr['completion_exact'] &= out['completion']==orig['completion']
                for x,y in zip(out['query'],orig['query']):
                    rr['queries']+=1;rr['total_exact'] &= x['total']==y['total']
                    rr['angular_parts_exact'] &= all(x['contributions'][j]['orientation_rotvec_deg']==y['contributions'][j]['orientation_rotvec_deg'] for j in x['contributions'])
                    if pr=='load_hidden':rr['applicable_queries']+=1
                    if k=='load_gate' and pr!='load_hidden':rr['unchanged_outside_gate'] &= x==y
                    for key in ('position_mean_mm','orientation_rotvec_deg'):
                        rr['closure']=max(rr['closure'],float(np.abs(sum(np.array(z[key]) for z in x['contributions'].values())-x['total'][key]).max()))
    for rec in r.values():
        if not all(rec[k] for k in ('total_exact','angular_parts_exact','completion_exact','cache_equal','unchanged_outside_gate')) or rec['closure']>5e-5:raise ArithmeticError(rec)
    c.atomic(d/'release_verification.json',{'checkpoint_sha256':{k:c.digest(d/('load_gate/best.pt' if k=='load_gate' else 'best.pt')) for k in models},'methods':r,'source':'ordinary FrozenScenePredictor public API; 24 development tasks and 456 queries per model','incumbent':c.digest(c.V5)})
if __name__=='__main__':main()
