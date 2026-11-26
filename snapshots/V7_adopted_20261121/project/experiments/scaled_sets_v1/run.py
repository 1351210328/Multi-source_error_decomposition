"""Fully matched seed-17 direct-set baselines; waits for each immutable scale cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,os
from pathlib import Path
import subprocess,sys,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SCALE=ROOT/'experiments/scale_plan_v1'
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
STAGES={'strict_growth_1200':(4200,32),'strict_growth_2500':(10000,48),'strict_standard':(22000,64)}
FIELDS=('step','scene','frame','profile','support','unique_support_poses','mechanism_extension')
def save(path,obj):
    tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    os.replace(tmp,path)

def spawn(label,args,out):
    print(label,flush=True)
    with out.open('a',buffering=1) as stream:
        subprocess.run([sys.executable,'-u','-B',*map(str,args)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)

def train_events(path):
    events=[]
    with (path/'events.jsonl').open() as reader:
        for line in reader:
            ev=json.loads(line)
            if ev['kind']=='train':events.append(tuple(ev[f] for f in FIELDS))
    return events

def paired(run,main,steps):
    a=train_events(run);b=train_events(main)
    if len(a)!=steps or a!=b:raise ValueError(f'Unmatched training sequence {len(a)} {len(b)}')
    return hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest()

def job(stage,arm):
    name=f'{stage}_set_{arm}_s17'
    run=ROOT/'runs'/name
    out=HERE/'results'/name;out.mkdir(exist_ok=True,parents=True)
    cohort=SCALE/stage/'physical_cohort.json'
    while not cohort.exists():time.sleep(30)
    steps,queries=STAGES[stage]
    args=[SCALE/'training/train_protocol.py','--source',HERE/'network','--cohort',cohort,'--run',name,
          '--steps',steps,'--seed',17,'--queries',queries,'--threads',2,'--lr',.00045,
          '--validate-every',steps//5,'--val-scenes',20,'--scene-block',3,'--support-pair-probability',.35,'--set-baseline']
    if arm=='total':args.append('--total-only')
    if not (run/'finished.json').is_file():
        if run.exists():raise RuntimeError(f'Existing unfinished run {name} requires inspection')
        spawn('train '+name,args,ROOT/'logs'/(name+'.log'))
    proof=verify_completed(run)
    save(out/'training_audit.json',proof)
    if not (out/'real/summary.json').is_file():
        program='score_total_baseline.py' if arm=='total' else 'score_frozen.py'
        spec=['--model-dir',run/'code','--checkpoint',run/'best.pt','--output',out/'real']
        if arm=='parts':spec+=['--split','development']
        spawn('real-development '+name,[ROOT/'evaluation/v003'/program,*spec],out/'real.log')
    if not (out/'panel/finished.json').is_file():
        spawn('virtual-development '+name,[HERE/'panel.py','--run',name],out/'panel.log')
    reference=ROOT/'runs'/(stage+'_v009_s17')
    while not (reference/'finished.json').is_file():time.sleep(30)
    paired_sha=paired(run,reference,steps)
    verify_completed(reference)
    save(out/'matched_training.json',{'baseline':name,'reference':reference.name,'steps':steps,'queries':queries,
         'setup_fields':FIELDS,'matched_training_sha256':paired_sha,'training_and_evaluation_environment':sys.executable})
    return name

if __name__=='__main__':
    assert Path(sys.prefix).name=='genshin'
    p=argparse.ArgumentParser()
    p.add_argument('--stages',nargs='+',default=list(STAGES),choices=STAGES)
    args=p.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(job,stage,arm) for stage in args.stages for arm in ('total','parts')]
        for job in as_completed(jobs):print('finished',job.result(),flush=True)

