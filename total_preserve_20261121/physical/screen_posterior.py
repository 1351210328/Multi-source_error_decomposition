"""Score frozen-mechanics unknown-field estimators directly on local source labels."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch,json
from .posterior import variants
from .screen_trusted import H,simulation
from ..mix import eligible
from .. import root_tasks
from rebuild_v7_20261121.training.bridge import episode,stable
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
STEPS=(.05,.2,.5,1.)
def init():
    global net
    torch.set_num_threads(1);net=released()
@torch.no_grad()
def one(bat):
    sm={};ref={}
    for domain,fname in bat:
        f=Path(fname);z=np.load(f)
        if domain=='real':
            arm,b,s=f.stem.split('_');b=int(b);p,y,g=root_tasks.task(arm,'development',b,int(s));subset=(domain,arm,b)
        else:
            if not z['active']:continue
            sid='_'.join(f.stem.split('_')[:2]);b=int(f.stem.split('_')[2]);mode='_'.join(f.stem.split('_')[4:])
            sc=simulation(domain,sid);p,lab=episode(sc,z['s'],z['q'],'scene_hidden' if mode.startswith('onsite_') else mode,stable(sid,'local_mask_v1'))
            if mode.startswith('onsite_'):
                p['angle_mask'].zero_();p['observed'][:,3:]=0
                if mode=='onsite_groups':
                    for s in ('support','query'):
                        for k in ('kg','kg_mask','com','com_mask'):p[s][k].zero_()
            subset=(domain,mode,b)
        base=predict(net,p);ds=variants(net,p,base) if eligible(p) else {}
        if domain=='real':
            t=base['total'][:,:3].numpy();loss=root_tasks.mae(t,y,g);ref[subset]=ref.get(subset,0.)+loss
        else:
            e=z['u']-z['y'];assert np.allclose(z['u'],base['parts'][:,3,:3].numpy(),atol=1e-8)
        for k,d in ds.items():
            for a in STEPS:
                key=(k,a,*subset)
                if domain=='real':v=np.asarray(root_tasks.mae(t+a*d,y,g)-loss)
                else:
                    v=e+a*d
                    v=np.r_[(np.abs(v)<=.158004).sum(0)-(np.abs(e)<=.158004).sum(0),(np.abs(v)-np.abs(e)).sum(0),(v*v-e*e).sum(0),len(v)]
                sm.setdefault(key,np.zeros_like(v));sm[key]+=v
    return sm,ref
def main():
    items=[(domain,str(f)) for domain in ('neighborhood','native') for f in sorted((H/'local_cache'/domain/'development').glob('*.npz'))]
    items.extend(('real',str(f)) for f in sorted((H/'mix_dev').glob('*.npz')))
    final={};ref={}
    with ProcessPoolExecutor(12,initializer=init) as pool:
        for sm,r in pool.map(one,[items[i:i+28] for i in range(0,len(items),28)]):
            for k,v in sm.items():final.setdefault(k,np.zeros_like(v));final[k]+=v
            for k,v in r.items():ref[k]=ref.get(k,0.)+v
    rank=[];results=[]
    for key,a in sorted({k[:2] for k in final}):
        sub={k[2:]:v for k,v in final.items() if k[:2]==(key,a)}
        n_bad=sum(any(v[:3]<0) or any(v[3:9]>1e-8) for k,v in sub.items() if k[0]!='real')
        gains={k[1]:float((ref[k]+v)/5) for k,v in sub.items() if k[0]=='real' and k[2]==64}
        rank.append((n_bad,key,a,gains))
        for k,v in sub.items():results.append(dict(variant=key,step=a,domain=k[0],cell=k[1],budget=k[2],metrics=v.tolist()))
    root=H/'physical';(root/'posterior_screen.json').write_text(json.dumps(results));rank.sort(key=lambda x:x[0]);(root/'posterior_rank.json').write_text(json.dumps(rank))
    print(rank[:5],flush=True)
if __name__=='__main__':main()

