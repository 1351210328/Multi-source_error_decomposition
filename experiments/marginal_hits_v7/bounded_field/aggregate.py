"""Training and offline development comparison. Released numbers use independent direct-forward replay."""
import json,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;G=H.parent/'geometry_prior'
def run(role):
    f=sorted((H/'cache'/role).glob('*.npz'));expected={'train':1498,'development':1368}[role];assert len(f)==expected
    with np.load(G/(role+'_scene_counts.npz')) as z:
        ids=list(zip(map(str,z['sid']),map(int,z['budget'])));base=z['hits'][:,0].copy();n=int(z['rows'].sum())
    h=np.zeros((3,4,3),np.int64);h+=base.sum(0)[None,...]
    for p in f:
        with np.load(p) as z:
            e=z['err'].astype(float);delta=z['delta'].astype(float)
        orig=(np.abs(e)<=.158004).sum(0)
        for j,(a,b) in enumerate(((0,0),(1,0),(1,1))):
            d=a*delta[:,0]+b*delta[:,1];er=e.copy();er[:,:3]+=d;er[:,3]-=d.sum(1)
            h[j]+=(np.abs(er)<=.158004).sum(0)-orig
    return {'query_budget_pairs':n,'counts':h.tolist(),'pooled':(h.sum((1,2))/(12*n)).tolist(),'per_source':(h.sum(2)/(3*n)).tolist(),'precision_note':'paired approximate development/training diagnostics from float32 candidate caches, official comparison uses independent raw test and development runs'}
if __name__=='__main__':
    result={r:run(r) for r in ('train','development')};(H/'training_ablation.json').write_text(json.dumps(result,indent=2)+'\n');print({r:v['pooled'] for r,v in result.items()})

