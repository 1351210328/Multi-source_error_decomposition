import torch,numpy as np,json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from .root_tasks import task,mae
from .reference_transfer import candidates
H=Path(__file__).resolve().parent
def start():
    global net
    torch.set_num_threads(1);net=released()
def one(key):
    arm,b,s=key;p,y,g=task(arm,'development',b,s)
    with torch.inference_mode():
        z=predict(net,p);c=candidates(net,p,z);a=z['total'][:,:3]
        return [arm,b,s,dict(base=mae(a.numpy(),y,g),**{k:mae((a+d).numpy(),y,g) for k,d in c.items()})]
if __name__=='__main__':
    args=[(a,b,s) for a in ['UR5','R2700','R3100','R3330','KR300-1','KR300-2'] for b in (8,16,32,64) for s in (17,29,41,53,67)]
    with ProcessPoolExecutor(12,initializer=start) as pool:rows=list(pool.map(one,args))
    (H/'reference_dev.json').write_text(json.dumps(rows))
    for a in sorted({r[0] for r in rows}):
        z=[s for arm,b,seed,s in rows if arm==a and b==64]
        print(a,{k:round(np.mean([v[k] for v in z]),6) for k in z[0]})

