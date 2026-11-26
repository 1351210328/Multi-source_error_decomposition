"""Recreate all published simulated support/query episodes and check a support-only gate."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

H=Path(__file__).resolve().parent
P=H.parents[1]
R=P/"rebuild_v7_20261121"
sys.path[:0]=[str(P),str(R/"studies")]
from rebuild_v7_20261121.training import bridge,data
from total_preserve_20261121.physical.candidate import applicable,proximal_spread
import run_panel
from rebuild_v7_20261121.studies.variants import source_off,alternate_field

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()

def spec_list():
    groups=['development','calibration','test','heldout_model']
    core=[(r['role'],r) for r in data.plans() if r['role'] in groups]
    p=run_panel.panel()
    assert [r['scene_id'] for r in p]==read(R/'studies/panel_design.json')['scene_ids']
    extra=[json.loads(l) for l in (R/'external_m800/plan.jsonl').read_text().splitlines()]
    cases=core+[('intervention',r) for r in p]+[('external',r) for r in extra]
    assert Counter(f for f,_ in cases)==dict(development=370,calibration=370,test=370,heldout_model=600,intervention=86,external=6)
    return cases

def scenarios(family,r):
    g=R/'external_m800/generated' if family=='external' else R/'generation'
    sid=r['scene_id'];meta=read(g/'scenes'/(sid+'.json'));robot=read(g/'models'/(r['model']+'.json'))
    with np.load(g/'arrays'/(sid+'.npz'),allow_pickle=False) as z:
        arr={k:z[k] for k in z.files}
    cfg=[('base',arr,meta)]
    if family=='intervention':
        cfg+=[('field',*alternate_field(arr,meta,robot,sid))]
        cfg+=[('off'+str(k),*source_off(arr,meta,k)) for k in range(4)]
    return [(label,bridge.make_scene(a,m,robot)) for label,a,m in cfg]

def enumerate_case(family,r,only_budget=None,only_profile=None):
    sid=r['scene_id']
    scenes=scenarios(family,r);base=scenes[0][1]
    for kind,scene in scenes:
        assert np.array_equal(scene['pose'],base['pose']) and np.array_equal(scene['mass'],base['mass'])
        assert torch.equal(scene['geom']['q'],base['geom']['q'])
    profiles=(run_panel.PROFILES if family=='intervention' else (('position_only',) if family=='external' else (data.profile(r),)))
    foldseed=run_panel.seed(sid,'folds') if family=='intervention' else bridge.stable(sid,'evaluation')
    for budget in bridge.BUDGETS:
        if only_budget is not None and only_budget!=budget:continue
        folds=bridge.subsets(base,budget,foldseed)
        np.testing.assert_array_equal(np.sort(np.concatenate([q for s,q in folds])),np.arange(len(base['pose'])))
        for fi,(s,q) in enumerate(folds):
            for profile in profiles:
                if only_profile is not None and only_profile!=profile:continue
                maskseed=run_panel.seed(sid,profile,fi,'visibility') if family=='intervention' else bridge.stable(sid,'evalmask')
                for kind,scene in scenes:
                    public,target=bridge.episode(scene,s,q,profile,seed=maskseed)
                    yield budget,fi,s,q,profile,kind,public,target

def run_one(spec):
    family,r=spec;sid=r['scene_id'];rows=[]
    for budget,fi,s,q,profile,kind,public,_ in enumerate_case(family,r):
        support=public['support'];med,high=proximal_spread(support)
        flag=bool(applicable(support))
        assert flag==(med<=np.pi/3 and high<=2*np.pi/3)
        rows.append((family,r['model'],sid,budget,fi,profile,kind,len(q),ah(np.asarray(s,dtype='<i8')),ah(np.asarray(q,dtype='<i8')),ah(support['q'].numpy()),med,high,int(flag)))
    return rows

FIELDS=('family','model','scene','budget','fold','profile','variant','queries','support_ids_sha256','query_ids_sha256','support_q_sha256','median_rad','p90_rad','active')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=12);args=ap.parse_args()
    torch.set_num_threads(1)
    specs=spec_list();total=Counter();active=Counter();qn=Counter();hits=[]
    tmp=H/'domains.csv.tmp';out=H/'domains.csv'
    with tmp.open('w',newline='') as f,ProcessPoolExecutor(max_workers=args.workers) as pool:
        w=csv.writer(f);w.writerow(FIELDS)
        for i,rows in enumerate(pool.map(run_one,specs,chunksize=3),1):
            for row in rows:
                w.writerow(row);fam=row[0];total[fam]+=1;qn[fam]+=row[7]
                if row[-1]:
                    active[fam]+=1;hits.append(row)
            if not i%200:print(i,len(specs),dict(active),flush=True)
    assert total==dict(development=370*12,calibration=370*12,test=370*12,heldout_model=600*12,intervention=86*12*4*6,external=6*12)
    data_lock=read(R/'audit/complete_validation.json')
    for fam in ('development','calibration','test','heldout_model'):
        assert qn[fam]==6*data_lock['rows'][fam]
    assert qn['external']==72000
    tmp.replace(out)
    paths=[H/'domain_audit.py',P/'total_preserve_20261121/physical/candidate.py',R/'training/bridge.py',R/'training/data.py',R/'training/evaluate.py',R/'training/release.json',R/'studies/run_panel.py',R/'studies/variants.py',R/'studies/panel_design.json',R/'external_m800/score.py',R/'external_m800/COMPLETE.json',out]
    receipt={'status':'verified','model_checkpoint_sha256':read(R/'training/release.json')['checkpoint_sha256'],'installed_roles':dict(Counter(f for f,_ in specs)),'episodes':dict(total),'active_episodes':{k:active[k] for k in total},'query_exposures':dict(qn),'active_details':[dict(zip(FIELDS,row)) for row in hits],'hashes':{str(p.relative_to(P)):digest(p) for p in paths}}
    (H/'domain_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ('episodes','active_episodes','query_exposures')}),flush=True)
if __name__=='__main__':main()

