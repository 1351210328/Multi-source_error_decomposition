"""Paired seed and pose-group bootstrap for the registered UR5 primary endpoint."""
from pathlib import Path
import argparse, json, sys
import numpy as np
from real_data import BASE, SEEDS, frozen_manifest
def compute(candidate, split, baseline_root, repetitions=10000):
    candidate=Path(candidate); baseline_root=Path(baseline_root)
    m=frozen_manifest()['UR5']; ids=m['partitions'][split]
    unique,grp=np.unique([m['group_id'][i] for i in ids],return_inverse=True)
    count=np.bincount(grp).astype(float)
    loss={key:[] for key in ['candidate','gtpn']}
    for seed in SEEDS:
        a=np.load(candidate/f'UR5_n64_s{seed}.npz')
        b=np.load(baseline_root/f'gtpn_64_seed_{seed}'/f'{split}.npz')
        if list(a['ids'])!=ids or list(b['ids'])!=ids or not np.allclose(a['truth'],b['truth']): raise ValueError('Pair mismatch')
        for key,d in zip(loss,[a,b]):
            errors=np.abs(d['pred']-d['truth']).mean(axis=-1)
            loss[key].append(np.bincount(grp,errors))
    num,den=map(np.array,loss.values()); rng=np.random.default_rng(79191)
    seeds=rng.integers(len(SEEDS),size=(repetitions,len(SEEDS)))
    weights=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=repetitions)
    def distribution(a):
        return np.einsum('bg,bg->b',a[seeds].mean(1),weights)/(weights@count)
    nd,dd=distribution(num),distribution(den)
    ratio=nd/dd; upper=float(np.quantile(ratio,.95))
    c=float(num.sum()/(len(SEEDS)*len(ids)));b=float(den.sum()/(len(SEEDS)*len(ids)))
    return {'split':split,'seed':79191,'replicates':repetitions,'pose_groups':len(unique),'query_records':len(ids),'support_seeds':list(SEEDS),'candidate_macro_mae_mm':c,'gtpn_macro_mae_mm':b,'ratio':c/b,'ratio_interval_95_two_sided':np.quantile(ratio,[.025,.975]).tolist(),'ratio_upper95':upper,'delta_mae_mm':c-b,'delta_ci95_mm':np.quantile(nd-dd,[.025,.975]).tolist(),'candidate_ci95_mm':np.quantile(nd,[.025,.975]).tolist(),'upper_bound_within_margins':{str(k):upper<=1+k for k in (0,.05,.1)},'observed_within_historical_marker':bool(c<=1.1*np.mean([.1911,.1953,.1735])),'interpretation':'Development is exploratory; locked only describes generalization to new poses within this one measured installation.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--split',choices=['development','test'],default='development');p.add_argument('--baseline-root',type=Path,default=BASE/'runs');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    summary=compute(a.candidate,a.split,a.baseline_root)
    a.output.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
