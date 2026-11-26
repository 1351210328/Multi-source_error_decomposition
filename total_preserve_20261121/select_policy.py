"""Choose a shared support-validated blend using development data only; enumerate 0-loss source guards."""
from pathlib import Path
from itertools import product
import json,sys
import numpy as np
from . import mix
from .root_tasks import mae
H=Path(__file__).resolve().parent
SCHEMES=[['blend',axis,pw,base,gp] for axis,pw,base,gp in product((0,.5),(2,6,12),(.5,2.),(1.,3.))]
def real_rows():
    out=[]
    for f in sorted((H/'mix_dev').glob('*.npz')):
        arm,b,se=f.stem.split('_');z=dict(np.load(f));out.append((arm,int(b),z))
    return out
def collect(domain):
    ds=[]
    for f in sorted((H/'local_cache'/domain/'development').glob('*.npz')):
        z=dict(np.load(f))
        if z['active']:ds.append(((int(f.stem.split('_')[2]),'_'.join(f.stem.split('_')[4:])),z))
    return ds
def metrics(z,x):
    e=x-z['y']
    return np.r_[ (np.abs(e)<=.158004).sum(0),np.abs(e).sum(0),(e*e).sum(0)]
def summary(z,scheme):
    w,risk=mix.weights(z['cv'],z['groups'],z['pred'],scheme)
    delta=((z['pred']-z['pred'][:1])*w[:,None,:]).sum(0)
    # Confidence in the held-pose error margin relative to the baseline.
    base=np.abs(z['cv'][0]).mean(1)
    new=np.abs((w[:,None,:]*z['cv']).sum(0)).mean(1)
    g=z['groups'];gain=np.array([(base[g==i]-new[g==i]).mean() for i in np.unique(g)])
    score=(gain.mean()/(gain.std()/np.sqrt(max(1,len(gain)))+.005))
    return risk,score,delta
def canpass(d):return bool(np.all(d[:3]>=0) and np.all(d[3:]<=0))
def run():
    real=real_rows();sim={d:collect(d) for d in ('neighborhood','native')}
    assert len(real)==120 and all(sim.values())
    best=None;rank=[]
    for scheme in SCHEMES:
        a=[]
        for arm,b,z in real:
            risk,score,delta=summary(z,scheme);g=z['group'] if len(z['group']) else None
            baseline=mae(z['pred'][0],z['y'],g)
            alt=mae(z['pred'][0]+delta,z['y'],g)
            a.append((arm,b,risk,score,baseline,alt))
        tests=[]
        for domain,rows in sim.items():
            for b,z in rows:
                risk,score,delta=summary(z,scheme)
                dif=metrics(z,z['u']+delta)-metrics(z,z['u'])
                tests.append((domain,b,risk,score,dif))
        for limit,confidence in product((.08,.12,.18,.24,.32,.42,.55,.75,1.,1.5,100.),(0,1,2,3,4,6)):
            sums={};n=0;rs={}
            for domain,b,risk,score,d in tests:
                if risk<=limit and score>=confidence:
                    n+=1;sums.setdefault((domain,b),np.zeros(9));sums[domain,b]+=d
            if any(not canpass(d) for d in sums.values()):continue
            for arm,b,risk,score,baseline,alt in a:
                selected=alt if risk<=limit and score>=confidence else baseline
                rs.setdefault((arm,b),[]).append([baseline,selected])
            by={str(k):np.mean(v,axis=0).tolist() for k,v in rs.items()}
            rel=np.stack([np.mean(v,axis=0) for k,v in rs.items() if k[1]==64]);r=rel[:,1]/rel[:,0]
            ratios=np.asarray([v[1]/v[0] for v in by.values()])
            objective=float(np.mean(np.log(r))+.45*np.max(np.log(r))+.25*np.mean(np.log(ratios)))
            p=dict(scheme=scheme,limit=limit,confidence=confidence,objective=objective,sim_active=n,dev=by)
            rank.append(p)
            if best is None or objective<best['objective']:best=p
    if best is None:raise ValueError('No feasible candidate')
    (H/'screened_plans.json').write_text(json.dumps(sorted(rank,key=lambda p:p['objective'])[:15],indent=2))
    print('feasible',len(rank),'best',best,flush=True)
if __name__=='__main__':run()

