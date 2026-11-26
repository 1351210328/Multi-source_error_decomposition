"""Learn the entire feasible per-coordinate utility curve using only training episodes."""
import json,hashlib,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.ndimage import gaussian_filter1d
from features import GRID,TOL
H=Path(__file__).resolve().parent
def dataset(role):
    out={k:[] for k in ('x','v','n','b','profile','id')}
    for p in sorted((H/'cache'/role).glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            if not len(z['n']):continue
            for k in ('x','v','n','b'):out[k].append(z[k])
            out['id'].append(np.repeat(p.stem,len(z['n'])));out['profile'].append(np.repeat(str(z['profile']),len(z['n'])))
    return {k:np.concatenate(a) for k,a in out.items()}
class Curve(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(n,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,len(GRID)))
    def forward(self,x):return self.layers(x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    torch.set_num_threads(2);torch.manual_seed(41971)
    train=dataset('train');dev=dataset('development')
    assert len(list((H/'cache/train').glob('*.npz')))==1498
    assert len(list((H/'cache/development').glob('*.npz')))==228
    ids=train['id'];fit=np.array([int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%5!=0 for s in ids])
    x=train['x'];m=np.median(x[fit],axis=0);sd=np.maximum(np.quantile(x[fit],.85,axis=0)-np.quantile(x[fit],.15,axis=0),.05)
    norm=lambda x0:torch.as_tensor(np.clip((x0-m)/sd,-8,8),dtype=torch.float32,device='cuda')
    xx=norm(x);dd=norm(dev['x'])
    target=train['v']/train['n'][:,None]
    # Train on smoothed interval counts. Fit a scene-axis score distribution giving every physical unit equal width.
    yy=torch.as_tensor(gaussian_filter1d(target,1.2,axis=1),device='cuda',dtype=torch.float32)
    origin=len(GRID)//2;ixfit=np.flatnonzero(fit);hold=np.flatnonzero(~fit)
    rng=np.random.default_rng(50820)
    scores=[];winner=None;high=0;arch=[]
    for seed in (902,345):
        torch.manual_seed(seed);model=Curve(xx.shape[1]).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0015)
        for epoch in range(1,85):
            model.train()
            for idx in np.array_split(rng.permutation(ixfit),max(1,(len(ixfit)+255)//256)):
                pred=model(xx[idx]);loss=(pred-yy[idx]).square().mean()+.6*(pred[:,:]-pred[:,origin,None]-(yy[idx]-yy[idx,origin,None])).square().mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if epoch not in (8,16,28,44,64,84):continue
            model.eval()
            with torch.no_grad():v=model(xx[hold]).cpu().numpy()
            for bandwidth in (1.,3.):
                smooth=gaussian_filter1d(v,bandwidth,axis=1)
                for risk in (0.,.007,.02,.05):
                    idx=(smooth-risk*np.abs(GRID)[None,:]).argmax(1)
                    delta=int((train['v'][hold,idx]-train['v'][hold,origin]).sum())
                    scores.append((seed,epoch,bandwidth,risk,delta))
                    if delta>high:
                        high=delta;winner=(seed,epoch,bandwidth,risk)
                        torch.save({'state':model.state_dict(),'m':torch.tensor(m),'sd':torch.tensor(sd),'settings':winner},H/'curve.pt')
    if winner:
        ck=torch.load(H/'curve.pt',weights_only=True);model.load_state_dict(ck['state']);model.eval()
        with torch.no_grad():raw=model(dd).cpu().numpy()
        idx=(gaussian_filter1d(raw,winner[2],axis=1)-winner[3]*np.abs(GRID)[None,:]).argmax(1)
    else:idx=np.full(len(dev['n']),origin)
    d=dev['v'][np.arange(len(idx)),idx]-dev['v'][:,origin]
    dest={'role':'development','tolerance':TOL,'model':winner,'train_tuning_gain':int(high),'development_gain_hits':int(d.sum()),'eligible_query_axes':int(dev['n'].sum()),'oracle_training_only_diagnostic':int((train['v'].max(1)-train['v'][:,origin]).sum()),'development_gain_by_profile':{str(p):int(d[dev['profile']==p].sum()) for p in set(dev['profile'])},'development_gain_by_budget':{str(b):int(d[dev['b']==b].sum()) for b in set(dev['b'])},'fit_scenes':len(set(ids[fit])),'internal_tune_scenes':len(set(ids[~fit])),'deployable':bool(high and d.sum()>0),'scores':scores,'source_sha':sha(H/'features.py')}
    if winner:dest['weights_sha']=sha(H/'curve.pt')
    (H/'selection.json').write_text(json.dumps(dest,indent=2));print({k:v for k,v in dest.items() if k!='scores'},flush=True)
if __name__=='__main__': main()

