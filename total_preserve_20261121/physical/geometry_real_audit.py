"""Independent fixed-protocol same-workspace paired evaluation. No fitting or policy selection."""
import argparse,csv,hashlib,importlib,itertools,json
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from ..experts import evaluate as real
P=Path(__file__).resolve().parents[2]
ARCHIVE=P/'rebuild_v7_20261121/training/real'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init(module,dest):
    global net,forward,D
    torch.set_num_threads(1);net=released();forward=importlib.import_module(module).forward;D=dest
    real.init('test')
def axis_mae(y,g):
    _,idx=np.unique(g,return_inverse=True);h=np.bincount(idx)
    return np.stack([np.mean(np.bincount(idx,weights=np.abs(e))/h) for e in y.T])
@torch.inference_mode()
def one(task):
    arm,b,s,mode=task
    p,y,g,mask,su,qi=real.source(arm,b,s,'test',mode)
    external=arm.startswith('W')
    name=f'w{arm[-1]}_{mode}_n{b}_s{s}' if external else f'{arm}_n{b}_s{s}'
    ap=ARCHIVE/('kr300' if external else 'four')/(name+'.npz')
    with np.load(ap,allow_pickle=False) as z:
        assert np.array_equal(su,z['support']) and np.array_equal(qi,z['query']) and np.array_equal(y,z['truth']),name
        base=predict(net,p);old,src0=base['total'].numpy(),base['parts'].numpy()
        assert np.array_equal(old,z['total']) and np.array_equal(src0,z['parts']),name
    out=forward(net,p);new=out['total'].numpy();src=out['parts'].numpy()
    if not np.isfinite(new).all() or not np.isfinite(src).all():raise ValueError(name)
    cl=float(abs(new-src.sum(1)).max())
    if cl>1e-8:raise ValueError((name,cl))
    e0=old[:,:3]-y;e1=new[:,:3]-y;a0=axis_mae(e0[mask],g[mask]);a1=axis_mae(e1[mask],g[mask])
    changed=np.any(old[mask,:3]!=new[mask,:3],axis=1)
    diff=np.max(abs(src0[mask]-src[mask]),axis=0)
    res=dict(arm=arm,budget=b,seed=s,name=name,mode=mode,rows=len(qi),scored=int(mask.sum()),changed=int(changed.sum()),control_archive_sha256=sha(ap),new_mae=float(a1.mean()),base_mae=float(a0.mean()),base_axis_mae=a0.tolist(),new_axis_mae=a1.tolist(),base_vector_sse=float((e0[mask]**2).sum(1).mean()),new_vector_sse=float((e1[mask]**2).sum(1).mean()),base_vector_p95=float(np.quantile(np.linalg.norm(e0[mask],axis=1),.95)),new_vector_p95=float(np.quantile(np.linalg.norm(e1[mask],axis=1),.95)),max_closure_mm_deg=cl,max_abs_source_change_mm_deg=diff.tolist())
    if external:
        pairs=real.external.pair_ids(real.db,qi);k=min(pairs) if mode=='middle_mass_transfer' else max(pairs)
        d={int(k):i for i,k in enumerate(qi)}
        i=np.array([d[int(j)] for j,v in pairs[k]]);j=np.array([d[int(v)] for z,v in pairs[k]])
        for label,e in [('base',e0),('new',e1)]:res[label+'_load_delta_sse']=float(((e[j]-e[i])**2).sum(1).mean())
    dest=D/'cells'/(name+'.npz');np.savez_compressed(dest,support=su,query=qi,scored=mask,group=g,truth=y,baseline=old,candidate=new,baseline_parts=src0,candidate_parts=src)
    return res|{'file_sha256':sha(dest)}
def csvsave(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--module',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--expected-hash',required=True);ap.add_argument('--workers',type=int,default=16);a=ap.parse_args()
    if sha(a.lock)!=a.expected_hash:raise ValueError('Different lock file')
    d=a.output;d.mkdir(parents=True,exist_ok=True);(d/'cells').mkdir(exist_ok=True)
    m=importlib.import_module(a.module);candidate_sha=sha(Path(m.__file__))
    if not hasattr(m,'forward'):raise ValueError('Missing candidate entrypoint')
    spec=dict(candidate=a.module,program_sha=sha(Path(__file__)),forward_module_sha=candidate_sha,lock_sha=sha(a.lock),checkpoint=sha(P/'rebuild_v7_20261121/training/best.pt'),test='240 fixed pairs, no cross-workspace conditions; internal row-axis MAE, KR300 pose-group-weighted axis MAE; fixed archive match for all identities, total and every baseline part; JSON mode results and all paired raw predictions saved.')
    (d/'protocol.json').write_text(json.dumps(spec,indent=2))
    args=[(arm,b,s,mode) for arm,b,s in itertools.product(real.ARMS,real.BUDGET,real.SEEDS) for mode in (('local_known','local_masked','local_unlabelled','middle_mass_transfer') if arm.startswith('W') else ('local',))]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.module,d)) as pool:cases=list(pool.map(one,args))
    assert len(cases)==240 and sha(a.lock)==a.expected_hash and sha(Path(m.__file__))==candidate_sha
    (d/'cases.json').write_text(json.dumps(cases,allow_nan=False))
    grouped=defaultdict(list)
    for c in cases:grouped[c['arm'],c['budget'],c['mode']].append(c)
    hist={(r['arm'],r['n']):r for r in read(P/'total_preserve_20261121/experts/references.json')}
    rows=[]
    for (arm,b,mode),rs in grouped.items():
        assert len(rs)==5
        row=dict(arm=arm,budget=b,mode=mode,n_seeds=5,scored_query_exposures=sum(v['scored'] for v in rs),changed_query_exposures=sum(v['changed'] for v in rs))
        for label in ('base','new'):
            row[label+'_mae_mm']=float(np.mean([v[label+'_mae'] for v in rs]))
            for ax,av in zip('xyz',np.mean([v[label+'_axis_mae'] for v in rs],axis=0)):row[label+'_mae_'+ax+'_mm']=float(av)
            row[label+'_vector_rms_mm']=float(np.mean([np.sqrt(v[label+'_vector_sse']) for v in rs]))
            row[label+'_vector_p95_mm']=float(np.mean([v[label+'_vector_p95'] for v in rs]))
            row[label+'_load_delta_rms_mm']=float(np.mean([np.sqrt(v[label+'_load_delta_sse']) for v in rs])) if arm.startswith('W') else None
        h=hist[arm,b] if mode in ('local','local_known') else None
        row['history_best_mm']=h and h['best'];row['history_version']=h and '/'.join(h['ideal_methods'])
        row['meets_history']=None if h is None else bool(row['new_mae_mm']<=h['best']+1e-7)
        rows.append(row)
    csvsave(d/'by_workspace_mode_budget.csv',rows)
    main_rows=[r for r in rows if r['meets_history'] is not None];assert len(rows)==48 and len(main_rows)==24
    primary={'24_main':len(main_rows),'historical_best_met':sum(r['meets_history'] for r in main_rows),'better_than_rebuild':sum(r['new_mae_mm']<r['base_mae_mm']-1e-10 for r in main_rows),'same_as_rebuild':sum(abs(r['new_mae_mm']-r['base_mae_mm'])<=1e-10 for r in main_rows),'worse_than_rebuild':sum(r['new_mae_mm']>r['base_mae_mm']+1e-10 for r in main_rows),'worst_closure':max(v['max_closure_mm_deg'] for v in cases),'max_source_change_by_axis':np.max([v['max_abs_source_change_mm_deg'] for v in cases],axis=0).tolist()}
    out=dict(primary=primary,digests={f:sha(d/f) for f in ['cases.json','protocol.json','by_workspace_mode_budget.csv']})
    (d/'COMPLETE.json').write_text(json.dumps(out,indent=2));print(primary,flush=True)
if __name__=='__main__':main()
