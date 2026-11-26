"""Separate audit of raw study moments with model/site-cluster resampling. No network calls or refitting."""
from pathlib import Path
import json,hashlib
import numpy as np
from .conditions import V,sha,read,panel,masks
from .score import dump,lockonce,SOURCES
from .report_v8 import effect_metrics
H=V/'studies';IP=masks('studies').index('position_only');K=2000
def register():
    x=dict(method='Two-stage nonparametric bootstrap; resample robot models within seen/unseen groups, then the two installations per sampled model. Each model and installation has equal weight. Keep both field laws, all four switches, both queried folds and every support budget together. Limits percentile 2.5% and 97.5%, seeded, on independently trained V8 only. Population consists of the intentionally selected robot types. Units for hit differences are fractions.',seed=814632,replicates=K,sha=sha(Path(__file__)),primary='position-only supports, six budgets pooled, V8 deployed predictor',metrics=['conditional source pooled position hit rate','per-robot group spectral minus original hit fraction','difference between those paired differences across new/seen groups','own normalized response error','other source normalized response error','full response normalized error','projected gain'])
    lockonce(H/'CLUSTER_DESIGN.json',x)
def calc():
    register();official=read(H/'COMPLETE.json');assert official['signature']==sha(H/'SCORING_LOCK.json')
    rng=np.random.default_rng(814632);ans={};draws={};r0=panel('studies')
    for role in ('test','heldout_model'):
        arms=sorted({r['model'] for r in r0 if r['role']==role});samples=[];effect=[]
        for arm in arms:
            vv=[];ee=[]
            for r in (r for r in r0 if r['role']==role and r['model']==arm):
                with np.load(H/'cells'/(r['scene_id']+'.npz'),allow_pickle=False) as z:
                    assert str(z['signature'])==official['signature']
                    n=z['n'][:,IP,0].sum();x=z['source'][:,IP,:2,1,:,:3,0]
                    vv.append(x.sum((0,2,3))/(12*n))
                    ee.append(z['effect'][:,IP,:,1,:,0,:].sum(0)/n)
            assert len(vv)==2;samples.append(vv);effect.append(ee)
        sample=np.asarray(samples);raw=np.asarray(effect)
        selectors=rng.integers(len(arms),size=(K,len(arms),1));sites=rng.integers(2,size=(K,len(arms),2))
        b=sample[selectors,sites].mean((1,2));e=raw[selectors,sites].mean((1,2))
        base=sample.mean((0,1));tr=raw.mean((0,1));diff=b[:,1]-b[:,0]
        def ci(a,observed):return dict(point=float(observed),limits=np.percentile(a,[2.5,97.5]).tolist())
        att=[]
        for j,src in enumerate(SOURCES):
            t=np.array([effect_metrics(v[j],j)[:4] for v in e]);val=effect_metrics(tr[j],j)
            att.append(dict(source=src,own=ci(t[:,0],val[0]),others=ci(t[:,1],val[1]),matrix=ci(t[:,2],val[2]),projected_gain=ci(t[:,3],val[3])))
        ans[role]=dict(models=len(arms),sites=2*len(arms),original=ci(b[:,0],base[0]),spectral=ci(b[:,1],base[1]),paired_change=ci(diff,base[1]-base[0]),intervention=att)
        draws[role]=diff
    ans['spectral_loss_difference_heldout_minus_seen']=ci(draws['heldout_model']-draws['test'],ans['heldout_model']['paired_change']['point']-ans['test']['paired_change']['point'])
    doc=dict(method=read(H/'CLUSTER_DESIGN.json'),input_sha=sha(H/'COMPLETE.json'),intervals=ans)
    dump(H/'CLUSTER_INTERVALS.json',doc);print(json.dumps(ans,indent=2))
if __name__=='__main__':
    import sys
    register() if '--register' in sys.argv else calc()

