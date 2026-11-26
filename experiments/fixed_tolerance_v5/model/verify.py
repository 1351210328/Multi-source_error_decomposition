"""Compare frozen total and completion through the ordinary public prediction API."""
import json
from pathlib import Path
import numpy as np
import torch
from extract import HERE,OLD,atomic,digest,BUDGETS,open_world,episodes,schedule
from inference.predict import FrozenScenePredictor

def main():
    torch.set_num_threads(1);s=json.loads((HERE/'development_selection.json').read_bytes())
    names={'selected':HERE/'best.pt','research':HERE/'candidates'/(s['exploratory']+'.pt')}
    if (HERE/'position_only_selection.json').is_file():
        n=json.loads((HERE/'position_only_selection.json').read_bytes())['frozen'];names['position_only']=HERE/'candidates'/(n+'.pt')
    nets={k:FrozenScenePredictor(v,HERE/'code') for k,v in names.items()};old=FrozenScenePredictor(OLD)
    records={k:dict(total_exact=True,completion_equal=True,max_closure=0.,cached_direct_source_max_abs=0.,queries=0) for k in names}
    dev=schedule('development')
    for i,b in enumerate(BUDGETS):
        _,sid,_,profile,layout=dev[35*i];sc=open_world(sid,expected_split='development')
        ep=episodes(sc,b,21573,profile,layout)[0];pub=ep.task(ep.query_rows[:47])['inputs']
        original=old.predict(pub,old.condition(pub))
        for k,net in nets.items():
            rr=records[k];result=net.predict(pub,net.condition(pub));direct=net.predict(pub)
            rr['completion_equal'] &= original['completion']==result['completion']
            for r,d,p in zip(result['query'],direct['query'],original['query']):
                rr['queries']+=1;rr['total_exact'] &= r['total']==p['total']
                for field in ('position_mean_mm','orientation_rotvec_deg'):
                    sources=np.array([v[field] for v in r['contributions'].values()])
                    sd=np.array([v[field] for v in d['contributions'].values()])
                    rr['max_closure']=max(rr['max_closure'],float(np.abs(sources.sum(0)-np.array(p['total'][field])).max()))
                    rr['cached_direct_source_max_abs']=max(rr['cached_direct_source_max_abs'],float(np.abs(sources-sd).max()))
    for rr in records.values():
        if not rr['total_exact'] or not rr['completion_equal'] or max(rr['max_closure'],rr['cached_direct_source_max_abs'])>5e-5:raise ArithmeticError(rr)
    atomic(HERE/'release_verification.json',{'methods':records,'checkpoints':{k:digest(v) for k,v in names.items()},'canonical_public_interface':True,'support_budgets':list(BUDGETS),'profiles':'assigned public masks on six development sentinel scenes','decision_hash':digest(HERE/'development_selection.json')})
if __name__=='__main__':main()
