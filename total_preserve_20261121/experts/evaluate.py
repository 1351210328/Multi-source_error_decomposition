"""Development-only policy selection followed by frozen, pose-disjoint same-workspace replay."""
import argparse, csv, json, hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import numpy as np
import torch
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
sys.path.insert(0,str(ROOT))
from rebuild_v7_20261121.training.public_api import adapt
from . import estimator
POLICIES=('hard','soft','mean5')
ARMS=('UR5','R2700','R3100','R3330','W1','W2')
BUDGET=(8,16,32,64)
SEEDS=(17,29,41,53,67)

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,out):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');temp.replace(p)

def hist():
    v7=ROOT/'experiments/marginal_hits_v7/real_validation'
    v3=read(v7/'internal/run_20261120_world/results.json')
    early=read(ROOT/'experiments/full_coverage_v2/evaluation/previous_test_revalidation/finished.json')
    r=read(ROOT/'rebuild_v7_20261121/training/real/results.json')
    six={(x['machine'],x['budget']):x for x in r['summary'] if x['mode'] in ('local','local_known')}
    krs=list(csv.DictReader((v7/'kr300/scores_by_workspace_budget_mode.csv').open()))
    table=[]
    for arm in ARMS:
        for n in BUDGET:
            if arm.startswith('W'):
                w=arm[1];x=next(y for y in krs if y['workspace']==w and y['mode']=='local_known' and int(y['support'])==n)
                m={'V3':float(x['historical_v3_mae_mm']),'V7':float(x['v7_mae_mm']),'rebuild':six[w,n]['mae']}
            else:
                x=v3['models'][arm][str(n)];m={'V7':x['v7']['macro_mae'],'V3':x['v3']['macro_mae'],'rebuild':six[arm,n]['mae']}
                m.update({k:v['macro_mae'] for k,v in early['mean_metrics'][arm][str(n)].items()})
            table.append(dict(arm=arm,n=n,methods=m,best=min(m.values()),ideal_methods=[k for k,v in m.items() if abs(v-min(m.values()))<=1e-7]))
    save(H/'references.json',table)
    return table

def mod(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

def init(split):
    global internal,external,db,manifest,records
    torch.set_num_threads(1)
    internal=mod('old_project',ROOT/'experiments/full_coverage_v2/evaluation/common.py')
    manifest=internal.frozen_manifest();records=internal.projected_records(manifest,split)
    external=mod('kr_external',ROOT/'experiments/marginal_hits_v7/real_validation/kr300/run.py')
    db=external.data()

def source(arm,n,seed,split,mode):
    if arm.startswith('W'):
        w=int(arm[1]); ids=external.choose_support(db,w,n,seed,mode)
        if split=='test':qi=external.query_ids(db,w,mode)
        else:qi=np.flatnonzero((db['ws']==w)&(db['roles']=='technical'))
        external.require_same_workspace(db,w,ids,qi)
        pub=external.validate_inputs(db,ids,qi,mode)
        y=(db['observed']-db['nominal'])[qi];gid=db['group'][qi]
        if mode=='middle_mass_transfer':
            keep=~np.isin(db['mass'][qi],[4.,120.])
        else:keep=np.ones(len(qi),bool)
    else:
        m=manifest[arm];ids=m['support_order'][str(seed)][:n];qi=m['partitions'][split]
        pub=internal.task_input(arm,ids,qi,records[arm])
        y=np.stack([records[arm][x]['y'] for x in qi]);gid=np.arange(len(qi));keep=np.ones(len(qi),bool)
    if not arm.startswith('W') or mode=='local_unlabelled':
        for row in pub['support']+pub['query']:row['load_group_observed']=False
    pub['scene']['coordinate_system']['output_frame']='world';pub['scene'].pop('installation_rotation_wxyz',None)
    return adapt(pub),y,gid,keep,ids,qi

def work(args):
    arm,n,seed,split,mode,chosen=args;fname=f'{arm}_{mode}_n{n}_s{seed}';folder=H/split
    pub,y,gid,keep,ids,qi=source(arm,n,seed,split,mode)
    ctx=estimator.design(pub);n=len(ids);ix=np.arange(n);g=estimator.groups(ctx['angles'][:n]);err=np.empty((len(estimator.EXPERTS),n))
    for f in range(min(4,len(g))):
        val=np.concatenate(g[f::min(4,len(g))]);train=np.setdiff1d(ix,val)
        for j,ex in enumerate(estimator.EXPERTS):
            v=estimator.estimate(ctx,ex,train,val)
            err[j,val]=np.abs(v-ctx['observed'][val]).mean(1)
    loss=np.stack([err[:,block].mean(1) for block in g]).mean(0)
    query=np.arange(n,len(ctx['angles']));cache={};out={}
    for method in (POLICIES if chosen is None else (chosen,)):
        k={'hard':1,'soft':3,'mean5':5}[method];pool=np.argsort(loss)[:k]
        odds=-6*np.log(np.maximum(loss[pool],1e-9));w=np.exp(odds-odds.max());w/=w.sum()
        Y=np.zeros_like(y)
        for j,b in zip(pool,w):
            if j not in cache:cache[j]=estimator.estimate(ctx,estimator.EXPERTS[j],ix,query)
            Y+=b*cache[j]
        ae=np.abs(Y[keep]-y[keep]).mean(1)
        _,gids=np.unique(gid[keep],return_inverse=True)
        mae=np.mean(np.bincount(gids,weights=ae)/np.bincount(gids));out[method]=float(mae)
        if split=='test':
            np.savez_compressed(folder/(fname+'.npz'),total=Y,truth=y,support=ids,query=qi,loss=loss,selected=pool,weights=w)
    return dict(arm=arm,n=n,seed=seed,mode=mode,mae=out)

def run(split,workers):
    eligible=read(H/'selection.json')['policy'] if split=='test' else None
    if split=='test':assert sha(H/'estimator.py')==read(H/'selection.json')['program']
    folder=H/split;folder.mkdir(exist_ok=True)
    works=[(arm,n,seed,split,mode,eligible) for arm in ARMS for n in BUDGET for seed in SEEDS for mode in (('local_known','local_masked','local_unlabelled','middle_mass_transfer') if arm.startswith('W') and split=='test' else ('local_known',) if arm.startswith('W') else ('local',))]
    with ProcessPoolExecutor(workers,initializer=init,initargs=(split,)) as pool:
        results=[]
        for i,r in enumerate(pool.map(work,works),1):
            results.append(r)
            if i%20==0:print(split,i,len(works),flush=True)
    save(folder/'cells.json',results)
    groups={}
    for row in results:groups.setdefault((row['arm'],row['n'],row['mode']),[]).append(row)
    summaries=[dict(arm=a,n=n,mode=m,mae={k:float(np.mean([r['mae'][k] for r in v])) for k in v[0]['mae']}) for (a,n,m),v in groups.items()]
    save(folder/'summary.json',summaries)
    if split=='development':
        loss={k:np.mean([np.log(max(row['mae'][k],1e-8)) for row in summaries]) for k in POLICIES}
        select=min(loss,key=loss.get);save(H/'selection.json',dict(policy=select,score=loss,program=sha(H/'estimator.py'),selector=sha(Path(__file__)),rule='minimum mean log MAE across 6 real development sites and 4 support budgets; no formal test to select'))
        print(select,loss,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['references','development','test']);p.add_argument('--workers',type=int,default=16);args=p.parse_args()
    if args.mode=='references':hist()
    else:run(args.mode,args.workers)

