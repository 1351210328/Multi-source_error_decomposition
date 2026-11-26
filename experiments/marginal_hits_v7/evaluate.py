"""Exhaustive paired evaluation of the locked world-only checkpoint."""
import argparse,hashlib,json,os,sys
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path.insert(0,str(R))
from inference.predict import FrozenScenePredictor
from experiments.world_sources_v4.model.collect import schedule
from experiments.world_sources_v4.budgets.world_budget import BUDGETS,open_world,episodes
V=R/'experiments/source_identification_v6/mechanics/load_gate';M=H/'bounded_field/release'
SOURCES=['installation','joint','payload','unknown']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def init():
    global old,new
    torch.set_num_threads(1)
    old=FrozenScenePredictor(V/'best.pt').model.eval();new=FrozenScenePredictor(M/'best.pt').model.eval()
def score(spec):
    role,sid,_,profile,layout=spec;folder=H/'evaluation'/role/'scenes';dest=folder/(sid+'.npz')
    if dest.exists():return
    seed={'test':701199,'development':21573,'calibration':813661}[role];scene=open_world(sid,role)
    hits=np.zeros((6,2,4,3),np.int64);sse=np.zeros_like(hits,dtype=np.float64)
    n=np.full(6,scene.n_rows,dtype=np.int64);tot=np.zeros((6,2));closure=0.;same4=np.zeros((6,2),np.int64);joint12=same4.copy()
    with torch.inference_mode():
        for bi,b in enumerate(BUDGETS):
            covered=np.zeros(scene.n_rows,np.uint8)
            for ep in episodes(scene,b,seed,profile=profile,layout=layout):
                public=ep.context()['inputs'];c0=old.condition(public);c1=new.condition(public)
                for a in range(0,len(ep.query_rows),512):
                    ix=ep.query_rows[a:a+512];pub=ep.task(ix)['inputs']
                    o=old(pub,support_cache=c0);v=new(pub,support_cache=c1)
                    if not torch.equal(o['total'],v['total']) or not torch.equal(o['parts'][:,:,3:],v['parts'][:,:,3:]):raise ArithmeticError('Changed frozen position, attitude or angular sources')
                    labels=ep.numeric(ix)[1];truth=labels['source_position_mean_mm']
                    total=v['total'][:,:3].double().numpy()
                    tnorm=np.linalg.norm(total-labels['total_position_mean_mm'],axis=-1)
                    tot[bi]+=np.array([tnorm.sum(),tnorm@tnorm])
                    for j,out in enumerate([o,v]):
                        parts=out['parts'][:,:,:3].double().numpy();e=parts-truth;ok=np.abs(e)<=.158004
                        if not np.isfinite(e).all():raise ArithmeticError('non-finite prediction')
                        closure=max(closure,float(np.max(np.abs(parts.sum(1)-total))))
                        hits[bi,j]+=ok.sum(0);sse[bi,j]+=np.square(e).sum(0);same4[bi,j]+=ok.all(1).sum();joint12[bi,j]+=ok.all((1,2)).sum()
                    covered[ix]+=1
            if not np.all(covered==1):raise ArithmeticError('Duplicate or uncovered query')
    if closure>5e-5:raise ArithmeticError('Conservation check failed')
    if role=='test':
        base=R/'experiments/source_identification_v6/evaluation/acceptance_50/scenes'/dest.name
        with np.load(base) as z:
            if not np.array_equal(z['counts'][1],hits[:,0]):raise ArithmeticError('Independent exact V6 replay disagrees')
    tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,sid=sid,profile=profile,layout=layout,model=scene.model,n=n,hits=hits,sse=sse,total=tot,closure=closure,same4=same4,joint12=joint12);tmp.replace(dest)
def summarize(role,specs):
    folder=H/'evaluation'/role
    hs=[];ss=[];ns=[];pr=[];models=[];cl=[];tt=[];same=[];jt=[];hashes={}
    for _,sid,*_ in specs:
        p=folder/'scenes'/(sid+'.npz');hashes[sid]=sha(p)
        with np.load(p) as z:
            hs.append(z['hits']);ss.append(z['sse']);ns.append(z['n']);pr.append(str(z['profile']));models.append(str(z['model']));tt.append(z['total']);cl.append(float(z['closure']));same.append(z['same4']);jt.append(z['joint12'])
    hs=np.stack(hs);ss=np.stack(ss);ns=np.stack(ns);tt=np.stack(tt);pr=np.asarray(pr);sm=np.stack(same);jt=np.stack(jt)
    def stats(g,b):
        h=hs[g][:,b].sum((0,1));s=ss[g][:,b].sum((0,1));n=int(ns[g][:,b].sum());den=12*n;hh=h.sum((1,2));t=tt[g][:,b].sum((0,1))
        return {'query_budget_pairs':n,'hits':hh.tolist(),'trials':den,'fraction':(hh/den).tolist(),'by_source_hits':h.sum(2).tolist(),'by_source_axis_hits':h.tolist(),'by_source_fraction':(h.sum(2)/(3*n)).tolist(),'source_vector_RMS_mm':np.sqrt(s.sum(2)/n).tolist(),'mean_total_vector_residual_mm':float(t[0]/n),'total_vector_RMS_mm':float(np.sqrt(t[1]/n)),'same_axis_all_four':(sm[g][:,b].sum((0,1))/(3*n)).tolist(),'all_12':(jt[g][:,b].sum((0,1))/n).tolist()}
    allsc=np.ones(len(specs),bool);allb=np.arange(6);overview=stats(allsc,allb)
    result={'role':role,'methods':['frozen_v6','bounded_field_v7'],'tolerance_mm':.158004,'required_fraction':.70,'installations':len(specs),'types':len(set(models)),'unique_rows':int(ns[:,0].sum()),'all':overview,'by_support':{str(k):stats(allsc,[j]) for j,k in enumerate(BUDGETS)},'by_profile':{str(p):stats(pr==p,allb) for p in sorted(set(pr))},'source_order':SOURCES,'exact_total_6d_equal_all_queries':True,'exact_source_attitude_equal_all_queries':True,'max_closure_mm':max(cl),'met':bool(10*overview['hits'][1]>=7*overview['trials'])}
    # Bootstrap by complete installation, retaining correlations between axes, queries and budgets.
    rng=np.random.default_rng(447192);weights=rng.multinomial(len(specs),np.full(len(specs),1./len(specs)),size=4000)
    counts=hs.sum((1,3,4));den=weights@(12*ns.sum(1));frac=(weights@counts)/den[:,None]
    result['installation_bootstrap_95pct']=np.quantile(frac,[.025,.975],axis=0).tolist();result['paired_gain_ci']=np.quantile(frac[:,1]-frac[:,0],[.025,.975]).tolist()
    write(folder/'results.json',result);write(folder/'receipt.json',{'lock':sha(M/'lock.json'),'results':sha(folder/'results.json'),'scenes':hashes})
    print(role,overview['hits'],overview['trials'],overview['fraction'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--role',choices=['development','test','calibration'],required=True);p.add_argument('--workers',type=int,default=32);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    lock=json.loads((M/'lock.json').read_bytes());assert sha(M/'best.pt')==lock['checkpoint_sha256'] and sha(V/'best.pt')==lock['parent_sha256']
    for name,d in lock['files'].items():
        if sha(M/'code'/name)!=d:raise RuntimeError('Frozen inference code changed')
    if a.role!='development':
        dev=json.loads((H/'evaluation/development/results.json').read_bytes())
        if not dev['met']:raise RuntimeError('Development gate failed')
    specs=schedule(a.role);dest=H/'evaluation'/a.role;(dest/'scenes').mkdir(exist_ok=True,parents=True)
    protocol={'program':sha(__file__),'lock':sha(M/'lock.json'),'scene_schedule_sha256':hashlib.sha256(json.dumps(specs).encode()).hexdigest(),'role':a.role,'threshold':.158004,'rule':'all rows once per support budget, full four sources and three world axes, 70% pooled; V6 paired raw prediction, exact same total and attitude enforced'}
    if (dest/'protocol.json').exists() and json.loads((dest/'protocol.json').read_bytes())!=protocol:raise ArithmeticError('Protocol mismatch')
    write(dest/'protocol.json',protocol)
    if a.smoke:init();score(next(s for s in specs if s[3]=='scene_hidden'));return
    with ProcessPoolExecutor(a.workers,initializer=init) as pool:
        for i,_ in enumerate(pool.map(score,specs),1):
            if i%40==0:print(i,len(specs),flush=True)
    summarize(a.role,specs)
if __name__=='__main__':main()

