"""Before retraining, compare the adopted implementation and V8 source port using the same archived weights.
This archive-only check is isolated from V8 training and does not create a new release.
"""
from concurrent.futures import ProcessPoolExecutor
import json,hashlib
from pathlib import Path
import torch
from V8.real import tasks
from total_preserve_20261121.geometry_addback import candidate as adopted
from rebuild_v7_20261121.training.public_api import released,adapt
from V8.geometry_addback import candidate
from V8.training import public_api
D=Path(__file__).resolve().parent
def init():
    global net
    torch.set_num_threads(1);net=released()
def one(c):
    public,_,_,q,_,_,_=tasks.project(*c)
    with torch.inference_mode():
        a=adopted.forward(net,adapt(public));b=candidate.forward(net,public_api.adapt(public))
    for key in a:
        assert a[key].dtype==b[key].dtype and torch.equal(a[key],b[key]),(c,key)
    return dict(key=tasks.key(*c),query=len(q),tested=list(a))
if __name__=='__main__':
    with ProcessPoolExecutor(10,initializer=init) as pool:rows=list(pool.map(one,tasks.cases()))
    assert len(rows)==240
    obj=dict(purpose='code-port identity only; the archived V7 parameters in this check never enter V8 fitting, model selection or formal scoring',identical_cases=len(rows),identical_queries=sum(r['query'] for r in rows),old_weights=tasks.sha(D.parents[1]/'rebuild_v7_20261121/training/best.pt'),public_manifest=tasks.sha(tasks.H/'manifest.json'),cells=rows)
    (D/'port_parity.json').write_text(json.dumps(obj,indent=1));print(obj['identical_cases'],obj['identical_queries'])

