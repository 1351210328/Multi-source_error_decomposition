"""Bounded CPU concurrency; strictly DEVELOPMENT-only evaluation of named training runs."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
RUNS=['strict_growth_1200_v012_s'+str(s) for s in (17,29,41)]+['strict_growth_2500_v012_s'+str(s) for s in (17,41)]+['strict_standard_v012_s'+str(s) for s in (17,29,41,53,67)]
JOBS=[(n,k) for n in RUNS for k in (['real','paired'] if '1200' in n else ['real'])]
def destination(name,kind):
    if kind=='real':return ROOT/'evaluation'/'v003'/'runs'/(name+'_dev')
    return HERE/'runs'/(name+'_paired')
def complete(name,kind):
    d=destination(name,kind)
    if kind=='real':return (d/'summary.json').is_file() and (d/'paired_ur5.json').is_file() and len(list(d.glob('*.npz')))==80
    return (d/'finished.json').is_file() and json.loads((d/'finished.json').read_text())['episodes']==144
def execute(name,kind):
    run=ROOT/'runs'/name;proof=verify_completed(run)
    out=destination(name,kind)
    if complete(name,kind):return
    if out.exists():raise RuntimeError('An incomplete published output already exists: '+str(out))
    work=out.parent/('.building_'+out.name+'_'+uuid.uuid4().hex)
    script=ROOT/'scripts'/'network_python';log=HERE/'logs'/(name+'_'+kind+'.log')
    with log.open('a') as stream:
        if kind=='paired':
            args=[script,ROOT/'evaluation/v008/paired_development.py','--run',name,'--output',work]
        else:
            args=[script,ROOT/'evaluation/v003/score_frozen.py','--model-dir',run/'code','--checkpoint',run/'best.pt','--output',work]
        subprocess.run(list(map(str,args)),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if kind=='real':
            subprocess.run(list(map(str,[script,ROOT/'evaluation/v003/paired.py','--candidate',work,'--output',work/'paired_ur5.json'])),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        (work/'training_lineage.json').write_text(json.dumps(proof,indent=1)+'\n')
        os.replace(work,out)
        if not complete(name,kind):raise RuntimeError('Output failed final completeness check')
def main(lock_name='dispatch.lock',status_name='status.json',capacity=2):
    with (HERE/lock_name).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done=set();failures={};active={}
        with concurrent.futures.ThreadPoolExecutor(max_workers=capacity) as pool:
            while len(done)+len(failures)<len(JOBS):
                for job,task in list(active.items()):
                    if not task.done():continue
                    try:task.result();done.add(job);print('complete',*job,flush=True)
                    except Exception as ex:failures[job]=str(ex);print('failure',*job,str(ex),flush=True)
                    active.pop(job)
                for job in JOBS:
                    if job in done or job in active or job in failures:continue
                    if complete(*job):done.add(job);continue
                    if len(active)<capacity and (ROOT/'runs'/job[0]/'finished.json').exists():
                        active[job]=pool.submit(execute,*job);print('started',*job,flush=True)
                status={'time':time.time(),'done':sorted(done),'active':sorted(active),'waiting':[j for j in JOBS if j not in done and j not in active and j not in failures],'failures':{str(k):v for k,v in failures.items()}}
                tmp=HERE/(status_name+'.tmp');tmp.write_text(json.dumps(status,indent=1)+'\n');os.replace(tmp,HERE/status_name)
                if len(done)+len(failures)<len(JOBS):time.sleep(10)
if __name__=='__main__':main()
