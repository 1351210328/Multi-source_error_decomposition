"""Deterministic model-blind resampling of physically inadmissible native initial draws."""
from pathlib import Path
from hashlib import sha256
import sys,time,os,subprocess,json

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
def read(p):return json.loads(p.read_bytes())
def save(plan,items):
    t=plan.with_suffix('.next');t.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in items));t.replace(plan)
def main():
    plan=[json.loads(x) for x in (D/'plan.jsonl').read_text().splitlines()]
    eff={r['scene_id']:dict(r) for r in plan}
    primary=int((D/'logs/pid').read_text())
    while Path(f'/proc/{primary}/cmdline').is_file():
        try:
            if not Path(f'/proc/{primary}/cmdline').read_bytes():break
        except FileNotFoundError:break
        time.sleep(1)
    for attempt in range(1,6):
        missing=[r for r in plan if not (D/'receipts'/(r['scene_id']+'.json')).exists()]
        if not missing:break
        dst=D/'rejections';dst.mkdir(exist_ok=True)
        for r in missing:
            sid=r['scene_id'];err=D/'errors'/(sid+'.json')
            if not err.exists():raise RuntimeError('Native job failed without physical rejection '+sid)
            e=read(err);print(attempt,sid,e['exception'],flush=True)
            if not any(k in e['exception'] for k in ('parameter gain','calibrat','joint limit','admissible','overlap','Unreasonable','converge')):
                raise RuntimeError('Unclassified failure needs independent inspection: '+str(e['exception']))
            err.rename(dst/(sid+f'_attempt{attempt-1}.json'))
            eff[sid]['scene_seed']=int(sha256(f'pose-admissibility-only|{r["scene_seed"]}|retry{attempt}'.encode()).hexdigest()[:15],16)
            eff[sid]['native_physical_attempt']=attempt
        rplan=D/f'retry{attempt}.jsonl';save(rplan,[eff[r['scene_id']] for r in missing]);save(D/'effective_plan.jsonl',list(eff.values()))
        with (D/'logs'/f'physical_retry{attempt}.log').open('w') as logger:
            # Additional --plan overrides the launcher default. Only geometrically
            # inadmissible initial draws enter this deterministic retry queue.
            subprocess.run(['bash',str(D/'launch.sh'),'0','1','--plan',str(rplan)],cwd=ROOT,stdout=logger,stderr=subprocess.STDOUT,check=True)
    missing=[r['scene_id'] for r in plan if not (D/'receipts'/(r['scene_id']+'.json')).exists()]
    if missing:raise RuntimeError('Unresolved physical draws: '+repr(missing))
    save(D/'effective_plan.jsonl',list(eff.values()))
if __name__=='__main__':main()

