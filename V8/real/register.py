"""Freeze raw sources, pose identities, masks and public commands before learning V8 weights."""
import argparse,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
from . import tasks
H=tasks.H
def comparable(x,z):
    if isinstance(x,dict):
        assert set(x)==set(z);return all(comparable(x[k],z[k]) for k in x)
    if hasattr(x,'detach'):return np.array_equal(x.detach().cpu().numpy(),z.detach().cpu().numpy())
    return bool(np.array_equal(x,z))
def init(verify):
    global checker,adapt
    checker=None
    if verify:
        from total_preserve_20261121.experts import evaluate
        from rebuild_v7_20261121.training.public_api import adapt
        evaluate.init('test');checker=evaluate
def one(args):
    a,b,seed,m=args
    public,y,s,q,g,keep,pair=tasks.project(*args)
    if checker is not None:
        p0,y0,g0,keep0,s0,q0=checker.source(a,b,seed,'test',m)
        assert all(np.array_equal(x,z) for x,z in ((s0,s),(q0,q),(g,g0),(keep0,keep),(y0,y)))
        assert comparable(adapt(public),p0)
    return tasks.key(*args),dict(site=a,budget=b,seed=seed,mode=m,n=len(q),scored=int(keep.sum()),case_sha=tasks.fingerprint(public,s,q,y))
def main():
    p=argparse.ArgumentParser();p.add_argument('--check-original-projection',action='store_true');args=p.parse_args()
    with ProcessPoolExecutor(10,initializer=init,initargs=(args.check_original_projection,)) as pool:rows=dict(pool.map(one,tasks.cases()))
    assert len(rows)==240
    sources={str(f.relative_to(H)):tasks.sha(f) for d in ('raw','registered','references') for f in sorted((H/d).rglob('*')) if f.is_file() and '__pycache__' not in f.parts}
    design=dict(cases=rows,sources=sources,total_query_exposures=sum(r['n'] for r in rows.values()),scored_queries=sum(r['scored'] for r in rows.values()),comparison='same workspace, held-out poses, five fixed draws; query truth never supplied')
    out=H/'manifest.json';content=json.dumps(design,sort_keys=True,ensure_ascii=False,indent=1)+'\n'
    if out.exists() and out.read_text()!=content:raise ValueError('Real-task registration changed')
    if not out.exists():
        tmp=out.with_suffix('.tmp');tmp.write_text(content);os.replace(tmp,out)
    if args.check_original_projection:
        (H/'archive_equivalence.json').write_text(json.dumps(dict(cases_equal=240,checks='support/query IDs, truth, groups, score masks, all public packed fields',manifest=tasks.sha(out)),indent=2))
    print(len(rows),design['scored_queries'],tasks.sha(out),flush=True)
if __name__=='__main__':main()

