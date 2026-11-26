"""Report v006 developmental evidence without interpreting component truth from real data."""
from pathlib import Path
import json
import numpy as np
from real_data import BASE,SEEDS,ROBOTS,frozen_manifest
def compare(d,ref):
    by=[]
    for r in ROBOTS:
        a=[];b=[];m=frozen_manifest()[r];ids=m['partitions']['development']; ix=np.unique([m['group_id'][i] for i in ids],return_inverse=True)[1]; gn=ix.max()+1
        for seed in SEEDS:
            test=np.load(d/f'{r}_n64_s{seed}.npz');reference=ref(r,seed)
            if not np.array_equal(test['ids'],reference['ids']) or not np.allclose(test['truth'],reference['truth']):raise ValueError('Different validation samples')
            for dest,obj in [(a,test),(b,reference)]:
                dest.append(np.bincount(ix,np.abs(obj['pred']-obj['truth']).mean(1)))
        rng=np.random.default_rng(79191)
        seeds=rng.integers(5,size=(10000,5));w=rng.multinomial(gn,np.ones(gn)/gn,size=10000);n=w@np.bincount(ix)
        def boot(v):return np.einsum('bg,bg->b',np.array(v)[seeds].mean(1),w)/n
        av,bv=boot(a),boot(b)
        by.append({'robot':r,'candidate_mae_mm':np.mean(a)*gn/len(ix),'reference_mae_mm':np.mean(b)*gn/len(ix),'ratio':np.mean(a)/np.mean(b),'ratio_95_upper':np.quantile(av/bv,.95),'difference_mm':(np.mean(a)-np.mean(b))*gn/len(ix),'difference_95_ci_mm':np.quantile(av-bv,[.025,.975]).tolist()})
    return by
def baseline(r,s):
    sub=BASE.parent/'v003'/'runs'
    return np.load((sub/(f'gtpn_64_seed_{s}' if r=='UR5' else f'gtpn_{r}_64_seed_{s}'))/'development.npz')
def modelref(directory):return lambda r,s:np.load(directory/f'{r}_n64_s{s}.npz')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--adaptation',type=Path)
    a=p.parse_args();refs={'gtpn_single':baseline,'fixed_physical_prior':modelref(BASE.parent/'v005'/'runs'/'initial_affine_prior')}
    if (BASE/'runs'/'ensemble_dev'/'ensemble_summary.json').exists():refs['gtpn_5init_ensemble']=modelref(BASE/'runs'/'ensemble_dev')
    if a.adaptation:
        for mode in ('scratch_conditional','virtual_finetuned'):refs[mode]=modelref(a.adaptation/mode)
    out={k:compare(a.candidate,v) for k,v in refs.items()}
    if a.output.exists():raise FileExistsError(a.output)
    a.output.write_text(json.dumps(out,indent=2)+'\n')
