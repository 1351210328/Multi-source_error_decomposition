"""Purely diagnostic generator-mean amplitude cap evaluated on real development inputs."""
import itertools,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from ..root_tasks import task
from ..mix import eligible
H=Path(__file__).resolve().parent
P=H.parents[1]
D=H/'envelope_max_release'
def init():
    global net
    torch.set_num_threads(1);net=released()
@torch.inference_mode()
def one(item):
    arm,b,s=item;p,y,g=task(arm,'development',b,s)
    u=np.abs(predict(net,p)['parts'][:,3,:3].numpy())
    return dict(arm=arm,budget=b,seed=s,rows=len(y),eligible=bool(eligible(p)),max_abs_mm=u.max(axis=0).tolist(),exceed_6_72=int((u>6.72).sum()))
def main():
    gen=P/'rebuild_v7_20261121/generation'
    registry=json.loads((gen/'native/registry.json').read_bytes())['models']
    centers={r['key']:r['synthetic_error_policy']['model_mean_error_target_mm'] for r in registry if (gen/'models'/(r['key']+'.json')).exists()}
    assert len(centers)==43 and min(centers.values())==2
    arms=['UR5','R2700','R3100','R3330','KR300-1','KR300-2']
    args=list(itertools.product(arms,(8,16,32,64),(17,29,41,53,67)))
    with ProcessPoolExecutor(12,initializer=init) as pool:rows=list(pool.map(one,args))
    by={}
    for arm in arms:
        rs=[r for r in rows if r['arm']==arm];active=[r for r in rs if r['eligible']]
        by[arm]=dict(max_abs_mm=np.max([v['max_abs_mm'] for v in rs],axis=0).tolist(),eligible_tasks=len(active),all_candidate_coordinates=sum(3*r['rows'] for r in rs),exceed_6_72=sum(r['exceed_6_72'] for r in rs),eligible_exceed_6_72=sum(r['exceed_6_72'] for r in active))
    out=dict(detail=rows,by_arm=by,derivation='Conditional mean |mu_i| <= amplitude_i <= gain * 0.35 * target <= 8 * 0.35 * 1.2 * C = 3.36*C for this generator. WorldArrays.condition saves this conditional mean as source 4. Random observation noise (and actual real-robot errors) need not satisfy a deterministic cap.',number_generator_types=len(centers),min_center=min(centers.values()),max_center=max(centers.values()),min_formula_bound=6.72,real_match='Only UR5 has an exact synthetic model match. For all other real models compare against the lowest formula bound among all 43 generator catalog entries; do not assign known center to an absent model. Mechanism is diagnostic and never included in production fitting.')
    (D/'absolute_bound_on_real_development.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(by))
if __name__=='__main__':main()
