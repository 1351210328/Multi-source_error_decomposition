"""Register completed epoch snapshots and score development only, independently of the lab trainer."""
import argparse
import csv
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from common import HERE,ROOT,STUDY,ROBOTS,BUDGETS,atomic,digest,read
from snapshots import candidate_dir,lock

WATCH=HERE/'epoch_monitor'
SCHEDULE=WATCH/'schedule.json'
DEFAULTS=('coverage_v012_m41','coverage_simplex2_m41','coverage_simplex3_m41',
          'coverage_v012_std17','coverage_simplex3_std17')

def plan(new):
    with lock(WATCH/'schedule.lock'):
        jobs=read(SCHEDULE) if SCHEDULE.exists() else {}
        for name in new:
            candidate_dir(name)
            jobs[name]=[1,2]
        atomic(SCHEDULE,jobs)
    return jobs

def epoch_proof(name,k):
    folder=STUDY/'runs'/name; receipt=folder/f'epoch_{k}.json';weights=folder/f'epoch_{k}.pt'
    if not (receipt.is_file() and weights.is_file()):return None
    e=read(receipt);cfg=read(folder/'config.json')
    if e['epoch']!=k or e['groups_in_epoch']!=e['total_groups_in_epoch'] or e['weights_sha256']!=digest(weights):
        raise ValueError('Epoch receipt or weight hash mismatch')
    if cfg['arguments'].get('pilot_scenes') or Path(cfg['interpreter']).parent.parent.name!='genshin':
        raise ValueError('Expected a nonpilot genshin training run')
    for filename,h in cfg['snapshot'].items():
        if digest(folder/filename)!=h:raise ValueError('Training snapshot changed: '+filename)
    return dict(run=name,epoch=k,epoch_receipt=e,epoch_receipt_sha256=digest(receipt),
                saved_weights_sha256=digest(weights),training_config_sha256=digest(folder/'config.json'),
                snapshot_source=dict(cfg['snapshot']),cohort_sha256=cfg['cohort_sha256'],parent_sha256=cfg['parent_sha256'],
                scope='Training-epoch receipt gates development only; qualification requires independent full-row coverage audit.')

def evaluate_one(name,k,proof):
    tag=f'{name}_e{k}';run=STUDY/'runs'/name
    path=WATCH/'evidence'/(tag+'.json')
    if path.exists() and read(path)!=proof:raise ValueError('An earlier training identity used this epoch name')
    if not path.exists():atomic(path,proof)
    log=WATCH/'logs'/(tag+'.log');log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',buffering=1) as f:
        args0=[ROOT/'scripts/network_python',HERE/'evaluate.py']
        for arguments in (['register',tag,'--model-dir',run/'code','--checkpoint',run/f'epoch_{k}.pt','--training-proof',path],
                          ['development',tag]):
            subprocess.run(list(map(str,args0+arguments)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    return read(HERE/'development'/tag/'finished.json')

def table(panels):
    output=WATCH/'performance.csv';tmp=output.with_suffix('.tmp')
    fields=['candidate','robot','support_records','macro_mae_mm','mae_x_mm','mae_y_mm','mae_z_mm','frozen_v012_mm',
            'strong_physical_mm','gtpn_single_mm','gap_to_paper_110pct_mm','eligible_all_robots_at64',
            'installation_shift_mm','joint_shift_mm','payload_shift_mm','unknown_shift_mm']
    with tmp.open('w') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader()
        for name,p in panels.items():
            for r in ROBOTS:
                c=p['gtpn_and_paper_by_robot'][r]
                for budget in BUDGETS:
                    z=p['mean_metrics'][r][str(budget)];x=z['candidate'];src=p['mean_source_drift'][r][str(budget)]
                    writer.writerow(dict(candidate=name,robot=r,support_records=budget,macro_mae_mm=x['macro_mae'],
                        mae_x_mm=x['mae_xyz'][0],mae_y_mm=x['mae_xyz'][1],mae_z_mm=x['mae_xyz'][2],
                        frozen_v012_mm=z['frozen_v012']['macro_mae'],strong_physical_mm=z['strong_physical']['macro_mae'],
                        gtpn_single_mm=z['gtpn_single']['macro_mae'],gap_to_paper_110pct_mm=(x['macro_mae']-c['historical_110pct_marker_mm']) if budget==64 else '',
                        eligible_all_robots_at64=p['development_eligible_by_previous_rule'],
                        **{s+'_shift_mm':v['position_shift_mm'] for s,v in src.items()}))
    os.replace(tmp,output)

def operator():
    WATCH.mkdir(exist_ok=True)
    with (WATCH/'operator.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        visited={};failures={};retry_after={}
        prior='original_v012_s41';visited[prior]=read(HERE/'development'/prior/'finished.json')
        table(visited)
        while True:
            jobs=read(SCHEDULE);pending=[];t=time.time()
            for name,epochs in jobs.items():
                for k in epochs:
                    tag=f'{name}_e{k}'
                    if tag in visited:continue
                    if retry_after.get(tag,0)>t:
                        pending.append(tag)
                        continue
                    try:
                        proof=epoch_proof(name,k)
                        if proof is None:
                            pending.append(tag);continue
                        visited[tag]=evaluate_one(name,k,proof);failures.pop(tag,None);table(visited)
                        print('Verified development',tag,flush=True)
                    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,KeyError) as ex:
                        failures[tag]=str(ex);retry_after[tag]=t+90;pending.append(tag)
                        print('Retryable error',tag,repr(ex),flush=True)
            atomic(WATCH/'status.json',dict(verified=list(visited),pending=pending,errors=failures,
                   refreshed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            time.sleep(20)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('mode',choices=('initialize','add','watch'));cli.add_argument('names',nargs='*')
    a=cli.parse_args()
    if a.mode=='watch':operator()
    else:plan(DEFAULTS if a.mode=='initialize' else a.names)
