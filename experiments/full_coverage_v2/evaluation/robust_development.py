"""Predeclared independent, all-robot development comparison for the support-only total-position estimator."""
from collections import Counter
from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
from common import (HERE,PREVIOUS,ROBOTS,BUDGETS,SEEDS,atomic,digest,frozen_manifest,metrics,ordered_inputs,
                    paired_bootstrap,projected_records,read,task_input)
from robust_support import SupportMedianCalibration,geometric_median
from snapshots import lock

OUT=HERE/'robust_development'

def strong_prior():
    file=PREVIOUS/'v005/robust_connection.py';spec=importlib.util.spec_from_file_location('frozen_physical_comparison',file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    model=m.RobustConnectionPrior().eval()
    def predict(u):
        with torch.inference_mode():
            return model(u)['residual_mm'][len(u['support']):].numpy()
    return predict

def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    protocol={'split':'development','registered_before_scoring':True,'support_draws':list(SEEDS),'budgets':list(BUDGETS),
              'robots':list(ROBOTS),'loss':'equal pose groups, radial Huber 0.25 mm; outer 4 folds, inner up to 4 single-fold omissions',
              'weight_candidates':[0.,.25,.5,.75,1.],'source_position_comparison':'total only',
              'code_sha256':{f.name:digest(f) for f in (Path(__file__),HERE/'robust_support.py',PREVIOUS/'v005/robust_connection.py')},
              'reference_manifest_sha256':digest(PREVIOUS/'v001/manifest.json')}
    with lock(OUT/'operator.lock'):
        if (OUT/'protocol.json').exists() and read(OUT/'protocol.json')!=protocol:raise RuntimeError('Robust baseline changed')
        if not (OUT/'protocol.json').exists():atomic(OUT/'protocol.json',protocol)
        m=frozen_manifest();records=projected_records(m,'development');estimator=SupportMedianCalibration(strong_prior())
        invariance={};results={}
        for robot in ROBOTS:
            q=m[robot]['partitions']['development'];out=OUT/robot;out.mkdir(exist_ok=True)
            truth=np.array([records[robot][k]['y'] for k in q]);results[robot]={}
            for n in BUDGETS:
                errors={key:[] for key in ('original_mm','bagged_mm','position_mm')};weights=[]
                for s in SEEDS:
                    p=out/f'n{n}_s{s}.npz';desc=out/f'n{n}_s{s}.json'
                    sp=m[robot]['support_order'][str(s)][:n]
                    u=ordered_inputs(task_input(robot,sp,q,records[robot]))
                    if not desc.exists():
                        pred=estimator.predict(u);ctx=pred['conditioning']
                        for k in errors:
                            if not np.isfinite(pred[k]).all():raise ValueError('Nonfinite prediction')
                        frozen=PREVIOUS/'v005/runs/initial_affine_prior'/f'{robot}_n{n}_s{s}.npz'
                        with np.load(frozen) as prior:
                            assert list(prior['ids'])==q and float(np.max(np.abs(pred['original_mm']-prior['pred'])))<2e-5
                        np.savez_compressed(p,query=np.array(q),support=np.array(sp),**{k:pred[k] for k in errors})
                        atomic(desc,{'fit':ctx,'npz_sha256':digest(p)})
                    info=read(desc)
                    if digest(p)!=info['npz_sha256']:raise ValueError('Changed robust score')
                    with np.load(p) as v:
                        assert list(v['support'])==sp and list(v['query'])==q
                        for k in errors:errors[k].append(v[k]-truth)
                    weights.append(info['fit']['weight'])
                    if n==64 and s==17:
                        v1=estimator.predict(u)
                        changed=estimator.predict(dict(u,query=u['query'][:1]),context=v1['conditioning'])
                        ix=estimator.predict(dict(u,support=list(reversed(u['support'])),query=u['query'][:1]))
                        invariance[robot]=dict(subset_max_diff_mm=float(np.max(np.abs(changed['position_mm']-v1['position_mm'][:1]))),
                                               permutation_max_diff_mm=float(np.max(np.abs(ix['position_mm']-v1['position_mm'][:1]))),
                                               reverse_weight=ix['conditioning']['weight'],original_weight=v1['conditioning']['weight'])
                summary={k:float(np.mean(np.abs(v))) for k,v in errors.items()}
                g=[m[robot]['group_id'][i] for i in q]
                results[robot][str(n)]={'macro_mae_mm':summary,'weights':weights,
                    'adaptive_vs_original':paired_bootstrap(errors['position_mm'],errors['original_mm'],g)}
        rng=np.random.default_rng(132);x=rng.normal(size=(4,52,3));rot=np.linalg.qr(rng.normal(size=(3,3)))[0];shift=np.array([2.,-3.,4.])
        rotational=float(np.max(np.abs(geometric_median(x@rot+shift)-(geometric_median(x)@rot+shift))))
        assert rotational<1e-10
        assert max(max(z['permutation_max_diff_mm'],z['subset_max_diff_mm']) for z in invariance.values())<3e-5
        atomic(OUT/'summary.json',{'data':results,'invariance':invariance,'median_orthogonal_affine_test_max_mm':rotational,
                                  'interpretation':'Support-group robust estimation only. No true source labels. No previously used or newly registered test scored.'})
        print({r:results[r]['64']['macro_mae_mm'] for r in ROBOTS},flush=True)
if __name__=='__main__':main()
