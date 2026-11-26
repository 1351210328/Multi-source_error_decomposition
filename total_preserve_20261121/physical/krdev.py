"""Check the optional new local estimators on KR300's support pool, excluding official query groups."""
from concurrent.futures import ProcessPoolExecutor
import os,sys,json
from pathlib import Path
import numpy as np
import torch
from rebuild_v7_20261121.training.public_api import adapt,released
from rebuild_v7_20261121.training.model import predict as forward
from . import advanced,candidate,calibrated
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
def init():
    global db,net,protocol,project
    sys.path.insert(0,str(ROOT/'experiments/source_refinement_v3/external'))
    import kr300,protocol,score_external as project
    db=kr300.data();net=released();torch.set_num_threads(1)
@torch.no_grad()
def task(key):
    w,b,s=key;ss=protocol.choose_support(db,w,b,s,'local_known')
    ids=np.flatnonzero((db['ws']==w)&(db['roles']=='support')&~np.isin(db['group'],db['group'][ss]))
    assert not set(ids).intersection(protocol.query_ids(db,w,'local_known'))
    p=project.validate_inputs(db,ss,ids,'local_known');p['scene']['coordinate_system']['output_frame']='world';p['scene'].pop('installation_rotation_wxyz',None)
    pp=adapt(p);base=forward(net,pp);e=base['total'][:,:3].numpy()-(db['observed'][ids]-db['nominal'][ids]);_,gid=np.unique(db['group'][ids],return_inverse=True)
    def score(e):return float(np.mean(np.bincount(gid,weights=np.abs(e).mean(1))/np.bincount(gid)))
    result={'base':score(e)}
    for family in [candidate,advanced,calibrated]:
        for tag,d in family.predict(pp,base).items():
            for a in (.25,.5,.75,1.):result[f'{tag}_{a}']=score(e+d.numpy()*a)
    return {'workspace':w,'budget':b,'seed':s,'eligible':bool(candidate.applicable(pp['support'])),'metrics':result,'queries':len(ids)}
def main():
    with ProcessPoolExecutor(10,initializer=init) as pool:
        records=list(pool.map(task,[(w,b,s) for w in (1,2) for b in (8,16,32,64) for s in (17,29,41,53,67)]))
    (H/'kr_dev.json').write_text(json.dumps(records))
    for w in (1,2):
        v=[r for r in records if r['workspace']==w and r['budget']==64]
        scores={k:np.mean([r['metrics'][k] for r in v]) for k in v[0]['metrics']}
        print('workspace',w,'base',scores['base'],'best',sorted(scores.items(),key=lambda x:x[1])[:6])
if __name__=='__main__':main()

