"""Fixed historical expert as direct-only comparator. Same-site development and locked real test conditions."""
import argparse, csv, hashlib, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

from . import direct
from ..experts import evaluate as replay
from ..root_tasks import mae
from experiments.marginal_hits_v7 import predict_world as old
from experiments.world_sources_v4.predict_world import world_inputs
from inference.predict import prepare

H=Path(__file__).resolve().parent
def init(split):
    global hist,role,canonical
    torch.set_num_threads(1);replay.init(split);role=split
    hist=old.load_predictor().model
    canonical=next(c for c in type(hist).__mro__ if c.__module__=='nested_geometry_base').forward.__globals__['canonical_support']

@torch.inference_mode()
def score(task):
    arm,budget,seed=task
    mode='local_known' if arm.startswith('W') else 'local'
    p,y,group,keep,s,q=replay.source(arm,budget,seed,role,mode)
    if arm.startswith('W'):raw=replay.external.validate_inputs(replay.db,s,q,mode)
    else:raw=replay.internal.task_input(arm,s,q,replay.records[arm])
    raw['scene'].setdefault('installation_rotation_wxyz',{'value':None,'observed_mask':False})
    raw['scene']['coordinate_system']['output_frame']='world'
    raw['scene']['coordinate_system']['scene_frame']={'datum':'fixed dataset-local reference; physical base registration unverified'}
    doc=canonical(prepare(world_inputs(raw)))
    t=time.perf_counter();native=hist._bank(doc)[0].double().numpy();native_s=time.perf_counter()-t
    t=time.perf_counter();packed=direct.total(None,p).numpy();packed_s=time.perf_counter()-t
    clean=direct.clean_total(None,p).numpy()
    internal=direct.internal_total(None,p).numpy()
    return dict(arm=arm,role=role,mode=mode,budget=budget,seed=seed,query_count=int(keep.sum()),
        native_mae=mae(native[keep],y[keep],group[keep]),packed_mae=mae(packed[keep],y[keep],group[keep]),clean_mae=mae(clean[keep],y[keep],group[keep]),internal_mae=mae(internal[keep],y[keep],group[keep]),
        max_axis_gap_mm=float(np.abs(native-packed).max()),mean_axis_gap_mm=float(np.abs(native-packed).mean()),native_seconds=native_s,packed_seconds=packed_s)

def main():
    cmd=argparse.ArgumentParser();cmd.add_argument('role',choices=['development','test','smoke']);cmd.add_argument('--workers',type=int,default=8);a=cmd.parse_args()
    role='development' if a.role=='smoke' else a.role
    tasks=[(arm,n,se) for arm in replay.ARMS for n in replay.BUDGET for se in replay.SEEDS]
    if a.role=='smoke':
        init(role)
        for t in [('UR5',64,17),('R2700',8,17),('W1',64,17)]:print(score(t),flush=True)
        return
    lock=H/'lock.json'
    data=json.loads(lock.read_bytes())
    for name,v in data['files'].items():
        assert hashlib.sha256((H/name).read_bytes()).hexdigest()==v,name
    if role=='test': assert (H/'development'/'cells.json').is_file()
    d=H/role;d.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(role,)) as pool:rows=list(pool.map(score,tasks))
    (d/'cells.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    summary=[]
    for arm in replay.ARMS:
        for n in replay.BUDGET:
            rs=[r for r in rows if r['arm']==arm and r['budget']==n]
            assert len(rs)==5
            out=dict(arm=arm,budget=n,max_axis_gap_mm=max(r['max_axis_gap_mm'] for r in rs))
            for name in ('native_mae','packed_mae','clean_mae','internal_mae','mean_axis_gap_mm','native_seconds','packed_seconds'):
                out[name]=float(np.mean([r[name] for r in rs]))
            summary.append(out)
    with (d/'scores.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    print(role,len(rows),max(x['max_axis_gap_mm'] for x in rows),flush=True)
if __name__=='__main__':main()
