"""Locked-candidate source and total evaluation on held-out local supports and queries."""
import argparse,csv,hashlib,importlib,inspect,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .local_protocol import installs,sample_episodes
from .score_local import metrics
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.model import predict as base_predict
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.bridge import episode,stable
H=Path(__file__).resolve().parent;SOURCES=('install','joint','load','unknown')

def init(args):
    global net,policy,rule
    torch.set_num_threads(1);net=released();policy=json.loads(args.policy.read_bytes())
    rule=getattr(importlib.import_module(args.module),args.function)

@torch.no_grad()
def one(rec):
    sc=data.load(rec);sid=rec['scene_id'];out=[]
    for budget,s,q in sample_episodes(sc,sid):
        for profile in ('position_only','mixed'):
            p,y=episode(sc,s,q,profile,stable(sid,'local_mask_v1'))
            ref=base_predict(net,p)
            obj=rule(net,p,ref,policy)
            if isinstance(obj,tuple):obj=obj[0]
            parts=obj['parts'];total=obj['total']
            if not torch.equal(parts[:,:,:][...,3:],ref['parts'][...,3:]) or not torch.equal(parts[:,:3,:3],ref['parts'][:,:3,:3]):raise ValueError('Frozen named mechanism or attitude changed')
            err=(total-parts.sum(1)).abs().max().item()
            if err>1e-8 or not torch.isfinite(total).all():raise ValueError('Invalid output')
            nc=((parts[:,3,:3]-ref['parts'][:,3,:3]).abs().max(1).values>0).sum().item()
            comparison=[]
            for pos in (ref['parts'],parts):
                m,o=metrics(pos[:,:,:3].numpy(),y[:,:,:3].numpy(),sc['observation'][q,:3])
                comparison.append((m.tolist(),o.tolist()))
            out.append(dict(role=rec['role'],install=sid,model=rec['model'],budget=budget,mask=profile,support_poses=len(np.unique(sc['pose'][s])),query=len(q),changed_queries=nc,worst_closure=err,sums=comparison))
    return out
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--role',required=True,choices=['development','calibration','heldout_model']);p.add_argument('--policy',required=True,type=Path);p.add_argument('--module',required=True);p.add_argument('--function',default='correction');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    root=a.output;root.mkdir(exist_ok=True,parents=True)
    ds=installs(a.role);sig={'policy':digest(a.policy),'module':a.module,'function':a.function,'code_sha':digest(inspect.getfile(importlib.import_module(a.module))),'role':a.role,'installs':[r['scene_id'] for r in ds],'sampling':digest(H/'local_protocol.py'),'scoring':digest(__file__)}
    fl=root/'run_spec.json'
    if fl.exists() and json.loads(fl.read_bytes())!=sig:raise ValueError('Existing run with different registry')
    fl.write_text(json.dumps(sig,indent=2))
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a,)) as pool:cases=[x for v in pool.map(one,ds) for x in v]
    (root/'paired_cases.json').write_text(json.dumps(cases,allow_nan=False))
    rows=[]
    for mode in ('all','position_only','mixed'):
        for b in ('all',8,16,32,64):
            subset=[r for r in cases if mode in ('all',r['mask']) and b in ('all',r['budget'])]
            if not subset:continue
            n=sum(r['query'] for r in subset)
            source=[np.sum([r['sums'][i][0] for r in subset],0) for i in (0,1)]
            total=[np.sum([r['sums'][i][1] for r in subset],0) for i in (0,1)]
            for j,src in enumerate(SOURCES):
                for k,axis in enumerate('xyz'):
                    before,after=[v[j,k] for v in source]
                    row=dict(role=a.role,mask=mode,budget=b,observations=n,changed_queries=sum(r['changed_queries'] for r in subset),cases=len(subset),source=src,axis=axis,before_hit=int(before[0]),after_hit=int(after[0]),before_mae=before[1]/n,after_mae=after[1]/n,before_rms=(before[2]/n)**.5,after_rms=(after[2]/n)**.5,before_total_observed_rms=(total[0][:,1].sum()/n)**.5,after_total_observed_rms=(total[1][:,1].sum()/n)**.5)
                    row['nondegraded']=bool(after[0]>=before[0] and after[1]<=before[1] and after[2]<=before[2])
                    rows.append(row)
    with (root/'source_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary={'installs_planned':len(ds),'installs_with_queries':len({r['install'] for r in cases}),'evaluated_budget_profile_pairs':len(cases),'queries_across_profiles_budgets':sum(r['query'] for r in cases),'changed_queries':sum(r['changed_queries'] for r in cases),'strict_aggregate_axes_pass':all(r['nondegraded'] for r in rows if r['budget']=='all' and r['mask']=='all'),'strict_axes_all_budget_mask_cells_pass':all(r['nondegraded'] for r in rows),'metric_csv_sha':digest(root/'source_metrics.csv'),'paired_data_sha':digest(root/'paired_cases.json'),'worst_closure':max(r['worst_closure'] for r in cases)}
    (root/'COMPLETE.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()

