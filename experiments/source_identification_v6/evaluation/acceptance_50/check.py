"""Fresh inference for both fixed position tolerances on every scored raw source coordinate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import multiprocessing as mp
import os
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.model.collect import schedule
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,BUDGETS
from inference.predict import FrozenScenePredictor
EVAL=HERE.parent;BUNDLE=EVAL.parent/'mechanics/load_gate'
LEVELS=(.1580035493562464,.158004)
SEED=701199
SOURCES=['installation','joint','payload','unknown']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,value):
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(p)
def init():
    global NET
    torch.set_num_threads(1)
    if sha(BUNDLE/'best.pt')!='6bdeec1868e8710ba083f18b0f9c264b515caf4452448f8415fde18cef5aea0c':raise RuntimeError('Checkpoint differs')
    NET=FrozenScenePredictor(BUNDLE/'best.pt').model.eval()
def score(spec):
    role,sid,_,profile,layout=spec;dst=HERE/'scenes'/(sid+'.npz')
    if dst.exists():return
    sc=open_world(sid,expected_split='test');N=np.zeros(6,dtype=np.int64)
    tallies=np.zeros((2,6,4,3),dtype=np.int64);folds=[];maxclosure=0.
    with torch.inference_mode():
        for bi,b in enumerate(BUDGETS):
            covered=np.zeros(sc.n_rows,dtype=np.uint8)
            for ep in episodes(sc,b,SEED,profile=profile,layout=layout):
                cache=NET.condition(ep.context()['inputs']);folds.append(ep.plan_digest)
                for offset in range(0,len(ep.query_rows),512):
                    ids=ep.query_rows[offset:offset+512]
                    pred=NET(ep.task(ids)['inputs'],support_cache=cache)
                    true=ep.numeric(ids)[1]['source_position_mean_mm']
                    got=pred['parts'][:,:,:3].double().numpy()
                    maxclosure=max(maxclosure,float(np.abs(got.sum(1)-pred['total'][:,:3].double().numpy()).max()))
                    # Use raw, unrounded float64 signed differences and independent <= comparisons.
                    absolute=np.abs(got-true)
                    if not np.isfinite(absolute).all():raise ArithmeticError('Invalid source residual')
                    for i,threshold in enumerate(LEVELS):tallies[i,bi]+=np.less_equal(absolute,threshold).sum(0)
                    covered[ids]+=1
            if not np.all(covered==1):raise ArithmeticError('Overlapping or missing query rows')
            N[bi]=sc.n_rows
    with np.load(EVAL/'scenes'/dst.name,allow_pickle=False) as saved:
        if list(saved['N'])!=list(N) or str(saved['profile'])!=profile or str(saved['layout'])!=layout:raise ArithmeticError('Wrong prior population')
        # Previously frozen score order is [v5, disabled, v6 load gate]. Check all 72 strict cells for this installation.
        old=saved['count'][:,2,:,:3]
        if not np.array_equal(tallies[0],old):raise ArithmeticError('Strict threshold replay mismatch')
    if (tallies[1]<tallies[0]).any() or maxclosure>5e-5:raise ArithmeticError('Invalid new score')
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,scene=sid,N=N,counts=tallies,max_closure=maxclosure,
        profile=profile,layout=layout,model=sc.model,fold_digests=folds,prior_sha256=sha(EVAL/'scenes'/dst.name));tmp.replace(dst)
def summarize(specs):
    totals=np.zeros((2,6,4,3),dtype=np.int64);denq=np.zeros(6,dtype=np.int64)
    hashes={};types=set();mx=0.
    for _,sid,*_ in specs:
        p=HERE/'scenes'/(sid+'.npz');hashes[sid]=sha(p)
        with np.load(p,allow_pickle=False) as z:
            totals+=z['counts'];denq+=z['N'];types.add(str(z['model']));mx=max(mx,float(z['max_closure']))
    if totals[0].sum()!=41591842 or 12*denq.sum()!=61629480:raise ArithmeticError('Published denominator or strict numerator mismatch')
    def score(h,n):return {'hits':int(h),'trials':int(n),'fraction':float(h/n)}
    both=[]
    for i,th in enumerate(LEVELS):
        c=totals[i]
        by_source={s:score(c[:,j,:].sum(),int(3*denq.sum())) for j,s in enumerate(SOURCES)}
        budgets={}
        for k,n in enumerate(BUDGETS):
            budgets[str(n)]={'pooled':score(c[k].sum(),denq[k]*12),'by_source':{s:score(c[k,j].sum(),denq[k]*3) for j,s in enumerate(SOURCES)},
                'hits_source_by_XYZ':c[k].tolist(),'trials_for_each_source_axis':int(denq[k])}
        both.append({'threshold_mm':th,'pooled':score(c.sum(),denq.sum()*12),'by_source':by_source,'by_budget':budgets,
            'by_world_axis':{axis:score(c[:,:,j].sum(),4*denq.sum()) for j,axis in enumerate('XYZ')},'hits_source_by_world_XYZ':c.sum(0).tolist()})
    decision=bool(2*totals[1].sum()>=12*denq.sum())
    doc={'estimand':'Fraction of source-position coordinates with |predicted source on axis minus true conditional source mean on same world axis| <= threshold. Every raw query, support budget, four sources and three Cartesian axes have equal weight.',
         'robot_models_in_test':len(types),'installations':len(hashes),'distinct_rows':int(denq[0]),'query_budget_pairs':int(denq.sum()),
         'metric_order':['strict historical','exact new tolerance'],'thresholds':both,'incremental_hits':int(totals[1].sum()-totals[0].sum()),
         'incremental_hits_by_budget_and_source':(totals[1]-totals[0]).sum(2).tolist(),'50pct_requirement_met_at_exact_tolerance':decision,
         'verified_prior_strict_cells':len(hashes)*6*4*3,'prior_strict_cells_different':0,'max_source_closure_roundoff_mm':mx,
         'checkpoint_sha256':sha(BUNDLE/'best.pt'),'protocol_sha256':sha(HERE/'protocol.json'),'scope':'simulation held-out installations on the registered mixed input profile protocol; source pooled coordinate probability, not four-way joint probability'}
    put(HERE/'results.json',doc);put(HERE/'receipt.json',{'results_sha256':sha(HERE/'results.json'),'fresh_scene_counts_sha256':hashes})
    print('Complete',[(v['threshold_mm'],v['pooled']) for v in both],decision,flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=40);a=ap.parse_args();specs=schedule('test');assert len(specs)==427
    doc={'raw_comparisons':'independently recompute predictions in genshin; compare absolute raw signed differences against both inclusive limits before any rounding. Never derive relaxed counts from old percentages. Historical per-axis integers used solely after raw replay to check the strict result.',
        'experiment':'v6 frozen load gate only','thresholds_mm':LEVELS,'source_order':SOURCES,'axis_order':['X','Y','Z'],'checkpoint_sha256':sha(BUNDLE/'best.pt'),
        'strict_baseline_sha256':sha(EVAL/'results.json'),'old_test_lock':sha(EVAL/'lock.json'),'prior_strict_total':[41591842,61629480],
        'program':sha(Path(__file__)),'side_effects':'evaluation only, no retraining/selection','seed':SEED,'budgets':list(BUDGETS),
        'scene_schedule_sha256':hashlib.sha256(json.dumps(specs).encode()).hexdigest()}
    cfg=HERE/'protocol.json';doc=json.loads(json.dumps(doc))
    if cfg.exists() and json.loads(cfg.read_bytes())!=doc:raise RuntimeError('Raw scoring protocol changed')
    put(cfg,doc)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,mp_context=mp.get_context('fork')) as pool:
        for i,_ in enumerate(pool.map(score,specs),1):
            if i%50==0:print(i,len(specs),flush=True)
    summarize(specs)
if __name__=='__main__':main()
