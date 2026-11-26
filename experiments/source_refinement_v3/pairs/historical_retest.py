"""Postselection replay of the unchanged, previously evaluated 8-parent E2 panel."""
import argparse
import csv
import fcntl
import importlib.util
import itertools
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import sys
import numpy as np
from dataset import HERE,STAGE,ROOT,blind_gate,read,digest
from audit_data import atomic

OLD_ROOT=ROOT/'experiments/full_coverage_v2/data/e2_v2'
ARCHIVE=ROOT/'experiments/final_protocol_v1/locked_native_interventions'
OUT=HERE/'historical_e2'
BASE=ROOT/'experiments/full_coverage_v2/runs/coverage_rebase_std17'
spec=importlib.util.spec_from_file_location('orig_e2_retest',OLD_ROOT/'paired_response.py')
orig=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=orig
spec.loader.exec_module(orig)


def same(q):
    return tuple(q[k] for k in orig.FIELDS)


def resolve(name):
    p=Path(name)
    return next(r/p for r in (ROOT,STAGE) if (r/p).exists())


def rows(path):
    return {same(a):a for a in (json.loads(x) for x in path.read_text().splitlines())}


def summarize(reg,new):
    parent=rows(OLD_ROOT/'selected_locked/results.jsonl')
    m839=rows(ARCHIVE/'results.jsonl')
    rnew={same(x):x for x in new}
    assert set(parent)==set(m839)==set(rnew) and len(rnew)==960
    groups=defaultdict(lambda:defaultdict(list))
    signatures=0
    for k,x in rnew.items():
        a,b=parent[k],m839[k]
        assert x['paired_original_rows_and_masks_sha256']==a['paired_original_rows_and_masks_sha256']
        assert abs(x['matched_response_rms_mm']-a['matched_response_rms_mm'])<1e-12
        assert abs(x['matched_response_rms_mm']-b['matched_response_rms_mm'])<1e-12
        signatures+=1
        for u,tkey,trkey,ukey in [('mm','matched_prediction_delta_rmse_mm','matched_response_rms_mm','vector_rmse_mm'),
                                  ('deg','matched_rotation_effect_geodesic_rmse_deg','matched_response_rotation_geodesic_rms_deg','rotvec_rmse_deg')]:
            data=[b[tkey],a[tkey],x[tkey],x[trkey]]
            groups[x['mechanism'],'total',u][x['parent']].append(data)
            for src in orig.SOURCES:
                vals=[r['source_effect_'+ukey][src] for r in (b,a,x)]
                vals.append(x['truth_effect_'+ukey][src])
                groups[x['mechanism'],src,u][x['parent']].append(vals)
    overview=[]
    for (m,src,unit),g in sorted(groups.items()):
        arr=np.array([np.mean(g[k],axis=0) for k in sorted(g)])
        idx=np.random.default_rng(190703).integers(len(g),size=(4000,len(g)))
        md=arr.mean(0);lo,hi=np.percentile((arr[:,2]-arr[:,1])[idx].mean(1),[2.5,97.5])
        overview.append(dict(mechanism=m,source=src,unit=unit,parents=len(g),cases=sum(map(len,g.values())),milestone_839=float(md[0]),
            parent_4300=float(md[1]),selected=float(md[2]),true_effect=float(md[3]),selected_minus_parent=float(md[2]-md[1]),
            paired95lo=float(lo),paired95hi=float(hi)))
    out=OUT/'blind';out.mkdir(exist_ok=True)
    with (out/'response.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=overview[0].keys());w.writeheader();w.writerows(overview)
    with (out/'cases.jsonl').open('w') as f:
        for x in sorted(new,key=same):f.write(json.dumps(x,sort_keys=True,allow_nan=False)+'\n')
    summary={'case_count':len(rnew),'matched_support_query_masks':signatures,'parents':len({q['parent'] for q in new}),'registration_sha256':reg,
             'csv_sha256':digest(out/'response.csv'),'cases_sha256':digest(out/'cases.jsonl'),'aggregates':overview}
    atomic(out/'finished.json',summary)
    lines=['# 既有 8 安装干预组复验','','使用原封存的 960 个任务作为历史复验。每个任务包含 16 个查询，同一型号、坐标、缺失模式、命令、支持与查询样本、随机种子和匿名组映射全部与全量父模型逐项匹配。既有 839 与全量父模型取锁定原评分；入选模型重新运行同一原生评估程序。这个面板曾评分，独立新安装证据另见上一级独立盲测。','',
      '| 干预 | 来源 | 单位 | 839/种子41 | 全量父 | 入选 | 入选减全量父（配对安装 95% 区间） |','|---|---|---|---:|---:|---:|---:|']
    labels={'nonlinear_compliance':'非线性柔顺','com_shift':'质心变化','joint_intervention':'质心与柔顺联合','total':'总量','installation':'安装','joint':'关节','payload':'负载','unknown':'未知'}
    for x in overview:
        lines.append(f"| {labels[x['mechanism']]} | {labels[x['source']]} | {x['unit']} | {x['milestone_839']:.6f} | {x['parent_4300']:.6f} | {x['selected']:.6f} | {x['selected_minus_parent']:+.6f} [{x['paired95lo']:+.6f}, {x['paired95hi']:+.6f}] |")
    (out/'历史三模型对照.md').write_text('\n'.join(lines)+'\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('rehearsal','blind'),required=True)
    ap.add_argument('--wait',action='store_true');args=ap.parse_args()
    partition='development' if args.mode=='rehearsal' else 'test'
    cfg=orig.design();assert cfg==read(OLD_ROOT/'design.json')
    parent_done=read(OLD_ROOT/'selected_locked/finished.json')
    assert digest(OLD_ROOT/'selected_locked/results.jsonl')==parent_done['artifacts']['results.jsonl']
    # Mark this historical regression as a supplemental test, distinct from the 24-parent study.
    OUT.mkdir(exist_ok=True)
    design={'role':'supplemental previously scored regression','historical_program_sha256':digest(OLD_ROOT/'paired_response.py'),
            'original_design_sha256':digest(OLD_ROOT/'design.json'),'baseline_results_sha256':digest(OLD_ROOT/'selected_locked/results.jsonl'),
            '839_results_sha256':digest(ARCHIVE/'results.jsonl'),'code_sha256':digest(Path(__file__)),'confidence':'paired physical parent bootstrap, 4000 resamples seed 190703'}
    des=OUT/'registered.json'
    if des.exists():assert read(des)==design
    else:atomic(des,design)
    if args.mode=='blind':
        decision=STAGE/'selection/locked.json'
        if args.wait:
            while not decision.exists() or not (HERE/'population_blind.json').exists():time.sleep(10)
        decision_sha=blind_gate();dec=read(decision);weight=resolve(dec['checkpoint']);model=resolve(dec['code_dir'])
    else:
        decision_sha=None;weight=BASE/'epoch_2.pt';model=BASE/'code'
    cohort=orig.families(partition)
    if args.mode=='rehearsal':cohort=cohort[:1]
    out=OUT/args.mode;out.mkdir(exist_ok=True)
    seal={'design_sha256':digest(des),'weight_sha256':digest(weight),'decision_sha256':decision_sha,'cases':960 if args.mode=='blind' else 12,
          'parents':[x['paired_parent_id'] for x in cohort],'scope':args.mode,'code_dir':str(model.relative_to(ROOT))}
    reg=out/'registered_job.json'
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    with (out/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'finished.json').exists():return
        with ProcessPoolExecutor(max_workers=len(cohort),mp_context=mp.get_context('fork')) as pool:
            batches=list(pool.map(orig.compare_parent,[(x,partition,weight,model,cfg,args.mode=='rehearsal') for x in cohort]))
        cases=list(itertools.chain.from_iterable(batches))
        assert len(cases)==len({same(r) for r in cases})==seal['cases']
        if args.mode=='blind':summarize(digest(reg),cases)
        else:atomic(out/'finished.json',dict(cases=len(cases),register_sha256=digest(reg)))


if __name__=='__main__':
    main()

