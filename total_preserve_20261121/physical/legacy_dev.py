"""Frozen historical V7 and reconstructed geometric estimates on development records only."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from total_preserve_20261121 import root_tasks
from rebuild_v7_20261121.training.public_api import adapt,released
from rebuild_v7_20261121.training.model import predict
from experiments.marginal_hits_v7 import predict_world as prev
from . import advanced,candidate
H=Path(__file__).resolve().parent
def init():
    global old,net
    torch.set_num_threads(1);old=prev.load_predictor();net=released()
def raw(arm,b,s):
    if arm.startswith('KR300'):
        h,db=root_tasks.external();w=int(arm[-1]);ids=np.asarray(h.choose_support(db,w,b,s,'local_known'))
        q=np.flatnonzero((db['roles']=='technical')&(db['ws']==w))
        assert np.all(db['roles'][q]!='query') and not set(db['group'][ids]).intersection(db['group'][q])
        p=h.validate_inputs(db,ids,q,'local_known');y=db['observed'][q]-db['nominal'][q];groups=db['group'][q]
    else:
        h,m,records=root_tasks.backend('development');it=m[arm];ids=it['support_order'][str(s)][:b];q=it['partitions']['development']
        assert not set(q).intersection(it['partitions']['test'])
        p=h.task_input(arm,ids,q,records[arm]);y=np.stack([records[arm][k]['y'] for k in q]);groups=None
    p['scene']['coordinate_system']['output_frame']='world'
    return p,y,groups
@torch.no_grad()
def run(spec):
    arm,b,s=spec;p,y,g=raw(arm,b,s);p=deepcopy(p)
    before=prev.predict(old,p);oldp=np.array([r['total']['position_mean_mm'] for r in before['query']])
    if not arm.startswith('KR300'):
        for r in p['support']+p['query']:r['load_group_observed']=False
    p['scene'].pop('installation_rotation_wxyz',None);pub=adapt(p);base=predict(net,pub)
    btot=base['total'][:,:3].numpy()
    others={'rebuild':btot,'legacy':oldp}
    pp=candidate.predict(pub,base);aa=advanced.predict(pub,base)
    for k,cor in {**pp,**aa}.items():others[k]=btot+cor.numpy()
    from itertools import product
    m={}
    for k,item in others.items():
        for a in ([1.] if k=='legacy' else [.0,.25,.5,.75,1.]):
            pred=oldp*(1-a)+item*a
            m[f'{k}.{a:g}']=root_tasks.mae(pred,y,g)
    (H/'legacy_cells_dev').mkdir(exist_ok=True)
    np.savez_compressed(H/'legacy_cells_dev'/f'{arm}_{b}_{s}',y=y,group=g if g is not None else np.array([]),**others)
    return {'arm':arm,'budget':b,'seed':s,'mae':m}
def main():
    names=['UR5','R2700','R3100','R3330','KR300-1','KR300-2']
    with ProcessPoolExecutor(9,initializer=init) as pool:rows=list(pool.map(run,[(a,64,s) for a in names for s in (17,29,41,53,67)]))
    (H/'legacy_dev.json').write_text(json.dumps(rows))
    for a in names:
        rr=[r for r in rows if r['arm']==a];m={n:np.mean([r['mae'][n] for r in rr]) for n in rr[0]['mae']}
        print(a,round(m['legacy.1'],6),round(m['rebuild.1'],6),sorted(m.items(),key=lambda x:x[1])[:5],flush=True)
if __name__=='__main__':main()

