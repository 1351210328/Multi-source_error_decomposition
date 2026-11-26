"""Independently replay the registered RNG schedule, including every planned standard-stage step."""
from pathlib import Path
import hashlib,json,random,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/scale_plan_v1/training'))
from train_protocol import interleave,PROFILES,WEIGHTS,BUDGETS
from run import train_events,STAGES

def audit(stage):
    names=[stage+'_set_total_s17',stage+'_set_parts_s17',stage+'_v009_s17',stage+'_v012_s17']
    runs=[ROOT/'runs'/n for n in names]
    cfg=[json.loads((p/'config.json').read_bytes()) for p in runs]
    shared=('seed','steps','queries','validate_every','val_scenes','lr','scene_block','support_pair_probability','remainder_probability','base_probability')
    if not all(all(c['arguments'][k]==cfg[0]['arguments'][k] for k in shared) and c['cohort_sha256']==cfg[0]['cohort_sha256'] for c in cfg[1:]):raise ValueError('Planned budget mismatch')
    entries=json.loads((runs[0]/'physical_splits.json').read_bytes())['entries']
    pool=json.loads((runs[0]/'consumed_pool.json').read_bytes())['train']
    expected=[];rng=random.Random(17);it=iter(())
    for step in range(1,STAGES[stage][0]+1):
        if (step-1)%3==0:
            sid=next(it,None)
            if sid is None:it=interleave(entries,pool,rng);sid=next(it)
        frame='actual_base' if rng.random()<.5 else 'scene'
        budget=rng.choice(BUDGETS);profile=rng.choices(PROFILES,weights=WEIGHTS)[0]
        ext=rng.random()<.2;npose=budget
        if rng.random()<.35:npose=budget//rng.choice((2,4))
        expected.append((step,sid,frame,profile,budget,npose,ext))
    lengths={}
    for n,p in zip(names,runs):
        ev=train_events(p);lengths[n]=len(ev)
        if ev!=expected[:len(ev)]:raise ValueError('First mismatched schedule: '+n)
    out={'full_schedule_steps':len(expected),'full_expected_sha256':hashlib.sha256(json.dumps(expected,separators=(',',':')).encode()).hexdigest(),
         'observed_and_matched_updates':lengths,'shared_budget':{k:cfg[0]['arguments'][k] for k in shared},
         'cohort_sha256':cfg[0]['cohort_sha256'],'rng':'Python seed17, stage-trainer interleave, masks, support and mechanism choices'}
    path=HERE/'results'/stage;path.mkdir(exist_ok=True)
    (path/'schedule_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

if __name__=='__main__':
    for stage in STAGES:print(stage,audit(stage)['observed_and_matched_updates'])

