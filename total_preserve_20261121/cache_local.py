"""Cache only development or reserved local data, preserving support/query identities."""
import itertools,argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,torch
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from rebuild_v7_20261121.training.bridge import make_scene,subsets,episode,stable
from .physical.local_protocol import installs,sample_episodes
from .mix import eligible,evidence,NAMES
H=Path(__file__).resolve().parent
def init():
    global net
    torch.set_num_threads(1);net=released()
def items(source,role):
    if source=='neighborhood':return installs(role)
    base=H/'local_native'
    path=base/'effective_plan.jsonl'
    if not path.exists():path=base/'plan.jsonl'
    rows=[json.loads(k) for k in path.read_text().splitlines()]
    return [r for r in rows if r['role']==role]
def cache(v):
    source,role,r=v;sid=r['scene_id']
    dest=H/'local_cache'/source/role;dest.mkdir(exist_ok=True,parents=True)
    if source=='neighborhood':
        sc=data.load(r);splits=[(b,0,s,q) for b,s,q in sample_episodes(sc,sid)]
    else:
        root=H/'local_native'
        assert (root/'receipts'/f'{sid}.json').is_file()
        robot=r.get('model',r.get('model_key'))
        with np.load(root/'arrays'/f'{sid}.npz',allow_pickle=False) as a:
            sc=make_scene(a,json.loads((root/'scenes'/f'{sid}.json').read_bytes()),json.loads((root/'models'/f'{robot}.json').read_bytes()))
        splits=[(b,i,s,q) for b in (8,16,32,64,128,256) for i,(s,q) in enumerate(subsets(sc,b,stable(sid,'local-native-evaluation')))]
    with torch.inference_mode():
        for b,i,s,q in splits:
            for prof in (('position_only','mixed') if source=='neighborhood' else ('position_only','mixed','scene_hidden','full','orientation_hidden','load_hidden','onsite_known','onsite_groups')):
                path=dest/f'{sid}_{b}_{i}_{prof}.npz'
                if path.exists():
                    with np.load(path) as prev:
                        if not prev['active'] or len(prev['pred'])==len(NAMES):continue
                p,y=episode(sc,s,q,'scene_hidden' if prof.startswith('onsite_') else prof,stable(sid,'local_mask_v1'))
                if prof.startswith('onsite_'):
                    p['angle_mask'].zero_();p['observed'][:,3:]=0
                    if prof=='onsite_groups':
                        for block in ('support','query'):
                            for k in ('kg','kg_mask','com','com_mask'):p[block][k].zero_()
                if not eligible(p):
                    np.savez_compressed(path,active=False,n=len(q),q=q,s=s);continue
                out=predict(net,p)
                pred,cv,g=evidence(net,p,out)
                np.savez_compressed(path,active=True,n=len(q),q=q,s=s,y=y.numpy()[:,3,:3],u=out['parts'][:,3,:3].numpy(),pred=pred,cv=cv,groups=g)
    return sid
if __name__=='__main__':
    import sys
    src,role=sys.argv[1:];rows=items(src,role);assert rows,role
    with ProcessPoolExecutor(16,initializer=init) as pool:r=list(pool.map(cache,[(src,role,row) for row in rows]))
    print('complete',src,role,len(r),flush=True)

