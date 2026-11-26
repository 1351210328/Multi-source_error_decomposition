"""Blind real-data replay using the registered V8 release. Every experiment stays in one work area."""
import argparse,csv,hashlib,json,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from . import tasks
from V8.training.public_api import released,adapt,run_model
from V8.training.model import predict
from V8.geometry_addback.candidate import forward
H=tasks.H
OUT=H/'results'
def init():
    global net,reg
    torch.set_num_threads(1);net=released();reg=json.loads((H/'manifest.json').read_bytes())
def metrics(e,g,keep,pair):
    _,idx=np.unique(g[keep],return_inverse=True)
    axis=np.stack([np.bincount(idx,weights=v)/np.bincount(idx) for v in np.abs(e[keep]).T]).mean(1)
    lengths=np.linalg.norm(e[keep],axis=1)
    return dict(mae=float(axis.mean()),xyz_mae=axis.tolist(),v_rmse=float(np.sqrt(np.mean(lengths**2))),v_p95=float(np.quantile(lengths,.95)),
           load_sse=(float(np.mean(np.sum((e[pair[:,1]]-e[pair[:,0]])**2,axis=1))) if pair is not None else None))
def one(c):
    a,b,seed,mode=c; name=tasks.key(*c); public,y,s,q,g,keep,pair=tasks.project(*c)
    assert reg['cases'][name]['case_sha']==tasks.fingerprint(public,s,q,y)
    with torch.inference_mode():
        p=adapt(public);base=predict(net,p);answer=run_model(net,public)
        # Exercise the JSON deployment API on every task and independently check the packed result.
        gold=forward(net,p)
        for k in gold:assert torch.equal(answer[k],gold[k]),(name,k)
    parts=answer['parts'].numpy();before=base['parts'].numpy()
    t=answer['total'].numpy();base_t=base['total'].numpy()
    assert np.isfinite(parts).all() and np.isfinite(t).all() and np.array_equal(parts[:,:3],before[:,:3]) and np.array_equal(parts[:,:,3:],before[:,:,3:])
    cl=float(np.max(np.abs(parts.sum(1)-t)));assert cl<1e-9
    changed=np.any(base_t!=t,axis=1)
    fp=OUT/'cells'/(name+'.npz')
    tmp=fp.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,support=s,query=q,truth=y,group=g,scored=keep,total=t,parts=parts,backbone=base_t,backbone_parts=before)
    tmp.replace(fp)
    return dict(site=a,budget=b,seed=seed,mode=mode,key=name,queries=len(q),scored=int(keep.sum()),changed=int(changed.sum()),chosen=bool(changed.any()),
        metric=metrics(t[:,:3]-y,g,keep,pair),backbone_metric=metrics(base_t[:,:3]-y,g,keep,pair),max_closure=cl,sha256=tasks.sha(fp))
def read_csv(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=12);args=parser.parse_args()
    (OUT/'cells').mkdir(exist_ok=True,parents=True)
    meta=json.loads((H/'manifest.json').read_bytes())
    for path,d in meta['sources'].items():assert tasks.sha(H/path)==d,path
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:rows=list(pool.map(one,tasks.cases()))
    assert len(rows)==240 and sum(r['queries'] for r in rows)==meta['total_query_exposures']
    refs={(r['arm'],int(r['budget']),r['mode']):r for r in read_csv(H/'references/adopted_geometry.csv')}
    hist={(r['site'],int(r['budget'])):r for r in read_csv(H/'references/historical_envelope.csv')}
    by=defaultdict(list)
    for r in rows:by[r['site'],r['budget'],r['mode']].append(r)
    summary=[]
    for (a,b,m),rs in by.items():
        assert len(rs)==5;ref=refs[a,b,m];v=np.mean([r['metric']['mae'] for r in rs]);primary=m in ('local','local_known')
        z=dict(site=a,budget=b,mode=m,scored=sum(r['scored'] for r in rs),active_draws=sum(r['chosen'] for r in rs),
            V8_mae_mm=v,V8_backbone_mae_mm=np.mean([r['backbone_metric']['mae'] for r in rs]),
            previous_geometry_mae_mm=float(ref['new_mae_mm']),V7_rebuild_mae_mm=float(ref['base_mae_mm']),
            historic_best_mm=float(hist[a,b]['project_mae_mm']) if primary else '',V8_vector_rms_mm=np.sqrt(np.mean([r['metric']['v_rmse']**2 for r in rs])),
            V8_p95_vector_mm=np.mean([r['metric']['v_p95'] for r in rs]),paired_load_rms_mm=np.sqrt(np.mean([r['metric']['load_sse'] for r in rs])) if a.startswith('W') else '')
        for k,l in enumerate('xyz'):z[l+'_mae_mm']=np.mean([r['metric']['xyz_mae'][k] for r in rs])
        summary.append(z)
    with (OUT/'by_cell.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    (OUT/'cases.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
    lock=H.parent/'training/release.json';release=json.loads(lock.read_bytes());checkpoint=H.parent/release['checkpoint'];assert tasks.sha(checkpoint)==release['checkpoint_sha256']
    doc=dict(real_same_workspace_cases=len(rows),primary_cells=24,all_conditions=len(summary),query_exposures=sum(r['queries'] for r in rows),scored_exposures=sum(r['scored'] for r in rows),max_closure=max(r['max_closure'] for r in rows),
        release_sha256=tasks.sha(lock),checkpoint=tasks.sha(checkpoint),manifest=tasks.sha(H/'manifest.json'),code=tasks.sha(Path(__file__)),cases=tasks.sha(OUT/'cases.json'),table=tasks.sha(OUT/'by_cell.csv'))
    tmp=OUT/'COMPLETE.tmp';tmp.write_text(json.dumps(doc,indent=2));tmp.replace(OUT/'COMPLETE.json');print(json.dumps(doc,indent=2),flush=True)
if __name__=='__main__':main()

