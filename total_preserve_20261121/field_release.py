"""Position-only research candidate, fitted on labelled and real development episodes."""
import json
from functools import lru_cache
from pathlib import Path
import torch
from rebuild_v7_20261121.training.model import predict
from . import mix,field
from .field_screen import load_class,budget_band,directions
H=Path(__file__).resolve().parent
@lru_cache(None)
def policy():return json.loads((H/'field_selection.json').read_text())
def correction(net,p,b,unused=None):
    if not mix.eligible(p):return b,None
    key=load_class(p)+':'+str(budget_band(len(p['support']['q'])))
    if key not in policy():return b,None
    rules=[r['rule'] for r in policy()[key]]
    pred,cv,groups=mix.evidence(net,p,b)
    ds=directions(dict(pred=pred,cv=cv,groups=groups),field.candidates(net,p,b))
    old=b['parts'][:,3,:3];delta=torch.zeros_like(old)
    for k,(idx,step,prior) in enumerate(rules):
        if step:delta[:,k]+=step*torch.from_numpy(ds[idx,:,k])
        if prior:delta[:,k]-=prior*old[:,k]
    if not torch.any(delta):return b,None
    part=b['parts'].clone();part[:,3,:3]+=delta
    total=b['total'].clone();total[:,:3]=part[:,:,:3].sum(1)
    return dict(b,parts=part,total=total),True
def forward(net,p):
    return correction(net,p,predict(net,p))[0]

