"""Check frozen public inference and per-task scoring replay including order and query subset."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from . import estimator,evaluate

H=Path(__file__).resolve().parent
def permute(p,section,idx):
    q=dict(p);q[section]={k:v[idx] for k,v in p[section].items()}
    if section=='support':
        q['observed']=p['observed'][idx]
        q['angle_mask']=p['angle_mask'][idx]
        if 'support_extra_variance_mm2' in p:q['support_extra_variance_mm2']=p['support_extra_variance_mm2'][idx]
    return q

def main():
    evaluate.init('test');gen=np.random.default_rng(20261121)
    records=[]
    # The frozen predict() is independent of published benchmark target labels.
    for arm in evaluate.ARMS:
        mode='local_known' if arm.startswith('W') else 'local'
        for n in (8,64):
            p,y,ids,keep,s,q=evaluate.source(arm,n,17,'test',mode)
            saved=np.load(H/'test'/f'{arm}_{mode}_n{n}_s17.npz')
            actual=estimator.predict(p).numpy()
            ip=np.max(np.abs(actual-saved['total']))
            idx=gen.permutation(n);shuffle=permute(p,'support',idx)
            qs=gen.permutation(len(q))[:min(len(q),37)];shuffle=permute(shuffle,'query',qs)
            pmax=np.max(np.abs(estimator.predict(shuffle).numpy()-actual[qs]))
            if ip>2e-8 or pmax>2e-7:raise ArithmeticError((arm,n,ip,pmax))
            records.append(dict(arm=arm,n=n,api_vs_saved=ip,support_order_and_query_subset=pmax))
    files=[H/f for f in ('estimator.py','evaluate.py','selection.json','references.json','historical_envelope.csv','historical_methods.csv','development/summary.json','test/summary.json','test/cells.json','verify.py')]
    checksum=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    envelope={'public_inference':records,'program':checksum(H/'estimator.py'),'files':{str(p.relative_to(H)):checksum(p) for p in files},'raw_predictions':{p.name:checksum(p) for p in (H/'test').glob('*.npz')}}
    assert len(envelope['raw_predictions'])==240
    evaluate.save(H/'EXPERT_COMPLETE.json',envelope)
if __name__=='__main__':main()

