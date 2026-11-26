"""Evaluate once after a development selection. Same public inputs as the archived real protocol."""
import argparse,csv,hashlib,importlib,itertools,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from rebuild_v7_20261121.training.bridge import make_scene,subsets,episode,stable
from .experts import evaluate as real
from .cache_local import items
from .root_tasks import mae
H=Path(__file__).resolve().parent
def init(module):
    global net,forward
    torch.set_num_threads(1);net=released();forward=importlib.import_module(module).forward
def fold(p):
    with torch.inference_mode():
        base=predict(net,p);out=forward(net,p)
    a,b=[x['parts'].numpy() for x in (base,out)];t,v=[x['total'].numpy() for x in (base,out)]
    assert np.array_equal(a[:,:3,:],b[:,:3,:]) and np.array_equal(a[:,:,3:],b[:,:,3:])
    closure=float(np.max(np.abs(b.sum(1)-v)))
    assert closure<=1e-9,closure
    return a,b,t,v,closure
def operate(arg):
    arm,n,se,mode=arg
    p,y,g,keep,s,q=real.source(arm,n,se,'test',mode)
    a,b,t,v,cl=fold(p)
    return dict(arm=arm,budget=n,seed=se,mode=mode,n=int(keep.sum()),base=mae(t[keep,:3],y[keep],g[keep]),new=mae(v[keep,:3],y[keep],g[keep]),changed=int(np.any(a[keep,3,:3]!=b[keep,3,:3],1).sum()),closure=cl,id_sha=hashlib.sha256(json.dumps([list(map(str,s)),list(map(str,q))],ensure_ascii=False).encode()).hexdigest())
def real_init(module):init(module);real.init('test')
def native(rec):
    root=H/'local_native';sid=rec['scene_id'];meta=json.loads((root/'scenes'/f'{sid}.json').read_bytes())
    with np.load(root/'arrays'/f'{sid}.npz') as z:sc=make_scene(z,meta,json.loads((root/'models'/(meta['robot_model']+'.json')).read_bytes()))
    rows=[]
    for n in (8,16,32,64,128,256):
        for i,(s,q) in enumerate(subsets(sc,n,stable(sid,'local-native-evaluation'))):
            for profile in ('position_only','mixed','scene_hidden','full','orientation_hidden','load_hidden','onsite_known','onsite_groups'):
                p,y=episode(sc,s,q,'scene_hidden' if profile.startswith('onsite_') else profile,stable(sid,'local_mask_v1'))
                if profile.startswith('onsite_'):
                    p['angle_mask'].zero_();p['observed'][:,3:]=0
                    if profile=='onsite_groups':
                        for block in ('support','query'):
                            for k in ('kg','kg_mask','com','com_mask'):p[block][k].zero_()
                a,b,t,v,cl=fold(p);err=np.stack([a,b])-y.numpy()[None]
                h=np.array([.158004]*3+[.0035938768489664867]*3)
                obs=sc['observation'][q,:3]
                m=np.stack([(np.abs(err)<=h).sum(1),np.abs(err).sum(1),(err**2).sum(1)],-1)
                rows.append(dict(sid=sid,model=meta['robot_model'],budget=n,profile=profile,fold=i,n=len(q),changed=int(np.any(a[:,3,:3]!=b[:,3,:3],1).sum()),closure=cl,sums=m.tolist(),obs_mae=np.abs(np.stack([t[:,:3],v[:,:3]])-obs).sum((1,2)).tolist()))
    return rows
def main():
    pp=argparse.ArgumentParser();pp.add_argument('kind');pp.add_argument('mod');pp.add_argument('dest');p=pp.parse_args()
    output=H/p.dest;output.mkdir(exist_ok=True)
    if p.kind=='real':
        args=[(a,b,s,m) for a,b,s in itertools.product(real.ARMS,real.BUDGET,real.SEEDS) for m in (('local_known','local_masked','local_unlabelled','middle_mass_transfer') if a.startswith('W') else ('local',))]
        with ProcessPoolExecutor(15,initializer=real_init,initargs=(p.mod,)) as pool:rows=list(pool.map(operate,args))
        (output/'real_cells.json').write_text(json.dumps(rows,allow_nan=False))
        grouped={}
        for r in rows:grouped.setdefault((r['arm'],r['budget'],r['mode']),[]).append(r)
        a=[dict(arm=arm,budget=b,mode=m,base=np.mean([r['base'] for r in rs]),new=np.mean([r['new'] for r in rs]),changed=sum(r['changed'] for r in rs),n=sum(r['n'] for r in rs)) for (arm,b,m),rs in grouped.items()]
        with (output/'real.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
        print('complete',len(rows),len(a),max(r['closure'] for r in rows))
    else:
        recs=items('native','test')
        with ProcessPoolExecutor(12,initializer=init,initargs=(p.mod,)) as pool:rows=[r for rs in pool.map(native,recs) for r in rs]
        (output/'native_cells.json').write_text(json.dumps(rows,allow_nan=False))
        groups={}
        for r in rows:
            for key in [('all',r['budget'],r['profile']),('all','all','all'),(r['model'],'all','all')]:
                v=groups.setdefault(key,dict(sums=np.zeros((2,4,6,3)),n=0,changed=0,obs=np.zeros(2)))
                v['sums']+=r['sums'];v['n']+=r['n'];v['changed']+=r['changed'];v['obs']+=r['obs_mae']
        detail=[]
        for (model,b,profile),v in groups.items():
            for src,axis in itertools.product(range(4),range(6)):
                orig,new=v['sums'][:,src,axis,:];n=v['n']
                detail.append(dict(model=model,budget=b,profile=profile,source=src,axis=axis,n=n,changed=v['changed'],base_hits=orig[0],new_hits=new[0],base_mae=orig[1]/n,new_mae=new[1]/n,base_rms=(orig[2]/n)**.5,new_rms=(new[2]/n)**.5,passes=bool(new[0]>=orig[0] and new[1]<=orig[1] and new[2]<=orig[2])))
        with (output/'native.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=detail[0]);w.writeheader();w.writerows(detail)
        print('complete',len(recs),len(rows),sum(r['n'] for r in rows),sum(r['changed'] for r in rows),max(r['closure'] for r in rows))
if __name__=='__main__':main()

