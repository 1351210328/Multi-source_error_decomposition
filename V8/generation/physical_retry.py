"""Prespecified native admissibility only. Never use model predictions or evaluate a source score."""
from pathlib import Path
from hashlib import sha256
import time, subprocess,os,json,shutil
H=Path(__file__).resolve().parent
REASONS=('exceeds hard joint limits','exceeds joint limits','No replacement pose satisfied','Insufficient admissible configurations','Unreasonable scene systematic-parameter gain','Unreasonable scene parameter gain','Unreasonable scene systematic parameter gain','Static compliance iteration failed','No nondegenerate compliance reference','Equilibrium residual','Unable to calibrate','calibration failed','did not converge')
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n');tmp.replace(p)
def seed(base,k):
    return int(sha256(f"world-V8-native-independent-20261121-r1|native-physical-admissibility|{base}|retry{k}".encode()).hexdigest()[:15],16)
def effective(record):
    p=H/'physical_retry'/record['scene_id']/'active.json'
    if not p.is_file():return record
    selected=read(p);assert selected['original_scene_seed']==record['scene_seed']
    assert selected['scene_seed']==seed(record['scene_seed'],selected['attempt'])
    return dict(record,scene_seed=selected['scene_seed'],physical_retry_attempt=selected['attempt'])
def service():
    directory=H/'physical_retry';directory.mkdir(exist_ok=True)
    rows={r['scene_id']:r for r in map(json.loads,(H/'plan.jsonl').read_text().splitlines())}
    while len(list((H/'receipts').glob('*.json')))<len(rows):
        for err in sorted((H/'errors').glob('*.json')):
            rec=read(err);sid=err.stem;orig=rows[sid]
            if rec.get('attempts',0)<3 or (H/'receipts'/(sid+'.json')).is_file():continue
            work=directory/sid;work.mkdir(exist_ok=True)
            if not any(t.lower() in rec['exception'].lower() for t in REASONS):
                write(work/'needs_inspection.json',rec);continue
            attempt=effective(orig).get('physical_retry_attempt',0)+1
            if attempt>5:raise RuntimeError('Native physical retry exhausted: '+sid)
            prefix=work/f'attempt_{attempt:02d}'
            shutil.copyfile(err,Path(str(prefix)+'_prior_rejection.json'))
            choice=dict(original_scene_seed=orig['scene_seed'],attempt=attempt,scene_seed=seed(orig['scene_seed'],attempt),reason=rec['exception'])
            write(work/'active.json',choice)
            candidate=effective(orig);plan=Path(str(prefix)+'_plan.jsonl')
            plan.write_text(json.dumps(candidate,sort_keys=True)+'\n')
            while True:
                loads=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                fits=[(u,-free,i) for i,free,u in (map(int,x.split(',')) for x in loads.splitlines()) if free>8192 and u<85]
                if fits:break
                time.sleep(12)
            gpu=min(fits)[2];env=dict(os.environ,V8_ASSIGNED_GPU=str(gpu),V8_PHYSICAL_RETRY=sid)
            print('RETRY',sid,choice,flush=True)
            with Path(str(prefix)+'_native.log').open('w') as log:
                subprocess.run(['bash',str(H/'launch.sh'),'25','26','--canary',sid,'--plan',str(plan)],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            accepted=H/'receipts'/(sid+'.json')
            if accepted.exists():write(work/'accepted.json',dict(choice,receipt_sha256=sha256(accepted.read_bytes()).hexdigest()))
        time.sleep(18)
if __name__=='__main__':service()
