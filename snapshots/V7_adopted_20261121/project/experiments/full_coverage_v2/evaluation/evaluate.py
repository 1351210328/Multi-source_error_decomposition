"""Register immutable predictors, evaluate developments, and revalidate once after a project decision."""
import argparse
from collections import defaultdict
import itertools
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
from common import (HERE, ROOT, PREVIOUS, STUDY, SOURCES, ROBOTS, SEEDS, BUDGETS, PAPER,
                    atomic, controls, digest, frozen_manifest, metrics, ordered_inputs, paired_bootstrap,
                    projected_records, read, task_input)
from snapshots import candidate_dir, load, lock, register, verify

CASES=list(itertools.product(ROBOTS,BUDGETS,SEEDS))
PROTOCOL=HERE/'protocol.json'

def protocol():
    paths=[HERE/x for x in ('evaluate.py','common.py','snapshots.py','default_loader.py')]
    paths += [PREVIOUS/'v001/manifest.json',PREVIOUS/'v001/real_data.py',PREVIOUS/'v003/real_data.py',
              PAPER,ROOT/'inference/observability.py',ROOT/'inference/predict.py']
    paths.extend(sorted((PREVIOUS/'v001/kuka_nominal').glob('*_macro.xacro')))
    paper=read(PAPER)['historical_reference']
    return dict(kind='real data controlled development and previous-test revalidation',
                historical_tests_previously_scored=True,new_independent_test_registered=False,
                budgets=list(BUDGETS),support_draws=list(SEEDS),robots=list(ROBOTS),
                primary_budget=64,units='mm, three-axis macro MAE',
                preceding_study='evaluation/locked_final',reference_checkpoint='strict_growth_1200_v012_s41',
                historical_markers_mm={r:paper[r]['working_110pct_marker_mm'] for r in ROBOTS},
                development_reference='n64 all four historical markers and <=1.10 times the stronger single/ensemble GTPN mean',
                revalidation_reference='n64 single-GTPN paired bootstrap ratio upper95 <=1.10; separately report ensemble, physical, old checkpoint and each historical marker',
                source_drift_measure='Mean Euclidean vector shift from the previous frozen model, recorded separately in mm and rotvec degrees; no real source or orientation labels available',
                source_sha256={str(p.relative_to(ROOT)):digest(p) for p in paths})

def check_decision(candidate):
    path=STUDY/'selected_real_retest.json';rule=STUDY/'real_selection_rule.md'
    if not path.is_file() or not rule.is_file():raise RuntimeError('Study-level selection decision and its frozen rule are required for retest')
    d=read(path);p=candidate_dir(candidate);dev=HERE/'development'/candidate/'finished.json'
    if (d.get('confirm_retest') is not True or d.get('candidate')!=candidate or
        d.get('weights_sha256')!=verify(candidate)['weights_sha256'] or
        d.get('snapshot_sha256')!=digest(p/'snapshot.json') or
        d.get('development_receipt_sha256')!=digest(dev) or d.get('selection_rule_sha256')!=digest(rule)
        or not d.get('selection_reason','').strip()):
        raise ValueError('Invalid or stale stage-level selected weights')
    return digest(path)

def run_cell(network,meta,records,part,r,n,s,folder):
    sp=meta[r]['support_order'][str(s)][:n];q=meta[r]['partitions'][part]
    if len(set(sp))!=n or set(meta[r]['group_id'][i] for i in sp)&set(meta[r]['group_id'][i] for i in q):
        raise ValueError('Invalid measurement/pose-group partition')
    u=ordered_inputs(task_input(r,sp,q,records[r]))
    if any('total_position_error_mm' in row or 'actual_orientation_wxyz' in row for row in u['query']):
        raise RuntimeError('Measured query outcome leaked into the candidate')
    with torch.inference_mode():z=network(u)
    y=z['total'].detach().cpu().numpy();a=z['parts'].detach().cpu().numpy()
    if y.shape!=(len(q),6) or a.shape!=(len(q),4,6) or not np.isfinite(y).all() or not np.isfinite(a).all():
        raise ValueError('Invalid predicted shape or nonfinite predictions')
    np.testing.assert_allclose(a.sum(1),y,atol=5e-5,rtol=1e-6)
    truth=np.array([records[r][i]['y'] for i in q])
    refs,old_total,old_parts,checks=controls(r,n,s,part,q,truth)
    delta=a-old_parts
    drift={k:{'position_shift_mm':float(np.linalg.norm(delta[:,j,:3],axis=1).mean()),
              'rotvec_shift_deg':float(np.linalg.norm(delta[:,j,3:],axis=1).mean())} for j,k in enumerate(SOURCES)}
    preds={'candidate':y[:,:3],**refs}
    entry=dict(robot=r,budget=n,seed=s,metrics={k:metrics(truth,v) for k,v in preds.items()},
               drift_vs_frozen_v012=drift,old_total_max_difference=float(np.abs(y-old_total).max()),
               old_parts_max_difference=float(np.abs(delta).max()),control_sha256=checks)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        stage=Path(temp)/'unit';stage.mkdir()
        np.savez_compressed(stage/'predictions.npz',query=np.array(q),support=np.array(sp),truth=truth,
                            total=y,parts=a,**refs)
        atomic(stage/'result.json',entry)
        atomic(stage/'commit.json',{f:digest(stage/f) for f in ('predictions.npz','result.json')})
        os.rename(stage,folder)

def verify_cell(cell):
    for f,h in read(cell/'commit.json').items():
        if digest(cell/f)!=h:raise ValueError('Evaluation cell changed')

def summarize(out,meta,part,context):
    result={};n64={};drifts={};commits={}
    for robot in ROBOTS:
        result[robot]={};drifts[robot]={};q=meta[robot]['partitions'][part]
        for n in BUDGETS:
            scores=defaultdict(list);movement=defaultdict(list);residuals=defaultdict(list)
            for s in SEEDS:
                cell=out/'cells'/f'{robot}_n{n}_s{s}';verify_cell(cell);row=read(cell/'result.json')
                commits[cell.name]=digest(cell/'commit.json')
                for k,v in row['metrics'].items():scores[k].append(v)
                for k,v in row['drift_vs_frozen_v012'].items():movement[k].append(v)
                if n==64:
                    with np.load(cell/'predictions.npz') as z:
                        assert list(z['query'])==q
                        residuals['candidate'].append(z['total'][:,:3]-z['truth'])
                        for method in set(scores)-{'candidate'}:residuals[method].append(z[method]-z['truth'])
            result[robot][str(n)]={k:{m:np.mean([v[m] for v in vals],axis=0).tolist() for m in vals[0]} for k,vals in scores.items()}
            drifts[robot][str(n)]={k:{m:float(np.mean([v[m] for v in vals])) for m in vals[0]} for k,vals in movement.items()}
            if n==64:
                g=[meta[robot]['group_id'][k] for k in q]
                paired={method:paired_bootstrap(residuals['candidate'],vals,g) for method,vals in residuals.items() if method!='candidate'}
                hist=read(PAPER)['historical_reference'][robot]['working_110pct_marker_mm']
                val=result[robot]['64'];y=val['candidate']['macro_mae']
                n64[robot]={'historical_110pct_marker_mm':hist,'candidate_macro_mae_mm':y,
                            'historical_point_pass':y<=hist,
                            'matched_gtpn_development_pass':y<=1.10*min(val[k]['macro_mae'] for k in ('gtpn_single','gtpn_ensemble')),
                            'paired_single_ratio_upper95_pass':paired['gtpn_single']['ratio_upper95']<=1.10,
                            'comparisons':paired}
    return dict(context=context,n_cells=len(commits),development_eligible_by_previous_rule=all(
                v['historical_point_pass'] and v['matched_gtpn_development_pass'] for v in n64.values()) if part=='development' else None,
                gtpn_and_paper_by_robot=n64,mean_metrics=result,mean_source_drift=drifts,cell_commits=commits)

def score(name,mode):
    if not PROTOCOL.is_file() or read(PROTOCOL)!=protocol():raise RuntimeError('Registered real-score protocol differs')
    formal=mode=='retest';part='test' if formal else 'development'
    with lock(HERE/'locks'/('retest.lock' if formal else name+'.lock')):
        decision=check_decision(name) if formal else None
        spec=verify(name);out=(HERE/'previous_test_revalidation') if formal else HERE/'development'/name
        context=dict(candidate=name,split='previously-scored-test-revalidation' if formal else 'development',
                     selection_sha256=decision,protocol_sha256=digest(PROTOCOL),snapshot_sha256=digest(candidate_dir(name)/'snapshot.json'),
                     weights_sha256=spec['weights_sha256'])
        if (out/'receipt.json').exists() and read(out/'receipt.json')!=context:raise RuntimeError('This endpoint already has another frozen run')
        if not (out/'receipt.json').exists():atomic(out/'receipt.json',context)
        if (out/'finished.json').exists():
            old=read(out/'finished.json')
            if old['context']!=context or len(old['cell_commits'])!=len(CASES):raise RuntimeError('Incomplete or changed final receipt')
            for key,h in old['cell_commits'].items():
                f=out/'cells'/key;verify_cell(f)
                if digest(f/'commit.json')!=h:raise RuntimeError('Final receipt mismatch')
            print('Previously verified',name,mode,flush=True);return
        torch.set_num_threads(2);net=load(name)
        meta=frozen_manifest();rows=projected_records(meta,part)
        (out/'cells').mkdir(parents=True,exist_ok=True)
        for r,n,s in CASES:
            cell=out/'cells'/f'{r}_n{n}_s{s}'
            if cell.exists():verify_cell(cell);continue
            run_cell(net,meta,rows,part,r,n,s,cell)
        final=summarize(out,meta,part,context);atomic(out/'finished.json',final)
        print(name,mode,final['n_cells'],{r:v['candidate_macro_mae_mm'] for r,v in final['gtpn_and_paper_by_robot'].items()},flush=True)

def main():
    if Path(sys.executable).parent.parent.name!='genshin':raise RuntimeError('Use genshin')
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='op',required=True)
    sub.add_parser('protocol')
    reg=sub.add_parser('register');reg.add_argument('name');reg.add_argument('--model-dir',type=Path,required=True)
    reg.add_argument('--checkpoint',type=Path,required=True);reg.add_argument('--loader',type=Path)
    reg.add_argument('--training-proof',type=Path)
    for op in ('development','retest'):sub.add_parser(op).add_argument('name')
    a=p.parse_args()
    if a.op=='protocol':
        obj=protocol()
        if PROTOCOL.exists() and read(PROTOCOL)!=obj:raise RuntimeError('Refusing replacement of the scoring protocol')
        if not PROTOCOL.exists():atomic(PROTOCOL,obj)
    elif a.op=='register':print(register(a.name,a.model_dir,a.checkpoint,a.loader,a.training_proof)['weights_sha256'])
    else:score(a.name,a.op)
if __name__=='__main__':main()
