import json,itertools,numpy as np,torch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from .root_tasks import task,mae
from . import mix
H=Path(__file__).resolve().parent
def init():
    global net
    torch.set_num_threads(1);net=released()
def one(k):
    arm,b,seed=k;p,y,g=task(arm,'development',b,seed)
    with torch.inference_mode():
        base=predict(net,p);base=base['total'][:,:3].numpy() if not mix.eligible(p) else base
        if isinstance(base,np.ndarray):
            pred=np.stack([base]*len(mix.NAMES));cv=np.zeros((len(mix.NAMES),b,3));groups=np.arange(b)
        else:pred,cv,groups=mix.evidence(net,p,base)
    dest=H/'mix_dev';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'{arm}_{b}_{seed}.npz',pred=pred,cv=cv,groups=groups,group=(g if g is not None else []),y=y)
if __name__=='__main__':
    tasks=itertools.product(('UR5','R2700','R3100','R3330','KR300-1','KR300-2'),(8,16,32,64),(17,29,41,53,67))
    with ProcessPoolExecutor(16,initializer=init) as pool:list(pool.map(one,tasks))

