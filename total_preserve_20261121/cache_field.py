import sys,numpy as np,torch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.bridge import make_scene,episode,stable
from rebuild_v7_20261121.training.model import predict
from rebuild_v7_20261121.training.public_api import released
from .mix import eligible
from .field import candidates
from .root_tasks import task
H=Path(__file__).resolve().parent
def init():
    global net
    torch.set_num_threads(1);net=released()
def real(f):
    arm,b,s=f.stem.split('_');p,y,g=task(arm,'development',int(b),int(s))
    with torch.inference_mode():
        v=predict(net,p);u=v['parts'][:,3,:3].numpy()
        d=candidates(net,p,v) if eligible(p) else np.zeros((6,len(y),3))
    np.savez_compressed(H/'field_dev'/f.name,delta=d,u=u)
def simulation(key):
    import json
    domain,role,sid,files=key
    if domain=='native':
        root=H/'local_native'
        with np.load(root/'arrays'/f'{sid}.npz') as a:
            meta=json.loads((root/'scenes'/f'{sid}.json').read_bytes());sc=make_scene(a,meta,json.loads((root/'models'/(meta['robot_model']+'.json')).read_bytes()))
    else:
        row=next(r for r in data.split(role) if r['scene_id']==sid);sc=data.load(row)
    out=H/'field_local'/domain/role;out.mkdir(exist_ok=True,parents=True)
    for f in files:
        z=np.load(f)
        if not z['active']:continue
        prof='_'.join(f.stem.split('_')[4:])
        p,y=episode(sc,z['s'],z['q'],'scene_hidden' if prof.startswith('onsite_') else prof,stable(sid,'local_mask_v1'))
        if prof.startswith('onsite_'):
            p['angle_mask'].zero_();p['observed'][:,3:]=0
            if prof=='onsite_groups':
                for block in ('support','query'):
                    for k in ('kg','kg_mask','com','com_mask'):p[block][k].zero_()
        with torch.inference_mode():v=predict(net,p);d=candidates(net,p,v)
        assert np.array_equal(v['parts'][:,3,:3].numpy(),z['u'])
        np.savez_compressed(out/f.name,delta=d)
if __name__=='__main__':
    import collections
    (H/'field_dev').mkdir(exist_ok=True);tasks=[]
    for dom in ['neighborhood','native']:
        bins=collections.defaultdict(list)
        for f in (H/'local_cache'/dom/'development').glob('*.npz'):bins['_'.join(f.stem.split('_')[:2])].append(f)
        tasks+=[(dom,'development',sid,files) for sid,files in bins.items()]
    with ProcessPoolExecutor(18,initializer=init) as pool:
        list(pool.map(real,(H/'mix_dev').glob('*.npz')));list(pool.map(simulation,tasks))
    print('complete',len(tasks),flush=True)

