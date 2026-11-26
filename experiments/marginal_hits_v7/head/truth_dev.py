"""Collect original float64 development labels in the canonical two-fold query order, for final integer verification only."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
import numpy as np
from extract import HERE,open_world,episodes,atomic,specs
def one(task):
    role,sid,_,profile,layout=task;dst=HERE/'exact_targets'/f'{sid}.npz'
    if dst.is_file():return
    sc=open_world(sid,expected_split='development');arr=[];ids=[]
    for ep in episodes(sc,8,21573,profile=profile,layout=layout):
        ix=ep.query_rows;arr.append(ep.numeric(ix)[1]['source_position_mean_mm']);ids.append(ix)
    z=np.concatenate(arr).astype(np.float64);row=np.concatenate(ids)
    if not np.array_equal(np.sort(row),np.arange(sc.n_rows)):raise RuntimeError('Not exhaustive')
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,position=z,order_digest=hashlib.sha256(row.tobytes()).hexdigest());tmp.replace(dst)
if __name__=='__main__':
    (HERE/'exact_targets').mkdir(exist_ok=True);rows=[s for s in specs('development') if s[2]==8];assert len(rows)==433
    with ProcessPoolExecutor(15) as pp:list(pp.map(one,rows))
    atomic(HERE/'exact_targets_complete.json',{'installations':len(rows),'verification':'simulated source conditional means in raw float64 precision'})
