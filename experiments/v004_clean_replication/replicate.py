"""Audit every gradient-producing step before running independent development comparisons."""
from pathlib import Path
import argparse,hashlib,json,math,os
import subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(run,panel_ids):
    e=read(run/'physical_splits.json')['entries']
    used=read(run/'consumed_pool.json');allowed=set(used['train']);dev=set(used['development_selection'])
    if allowed&dev or any(e[s]['split']!='train' for s in allowed) or any(e[s]['split']!='development' for s in dev|set(panel_ids)):
        raise ValueError('Inconsistent or overlapping partitions')
    parents={e[s].get('parent_fixed_scene_id',s) for s in allowed}
    if any(e[s].get('parent_fixed_scene_id',s) in parents for s in dev|set(panel_ids)):raise ValueError('Overlapping parent installation')
    ckpt=read(run/'finished.json')
    steps=ckpt['steps'];sequence=[];violations=[];gradients=[]
    with (run/'events.jsonl').open() as stream:
        for line in stream:
            event=json.loads(line)
            if event['kind']!='train':continue
            sequence.append(event['step']);gradients.append(float(event['grad_norm']))
            if event['scene'] not in allowed or not math.isfinite(gradients[-1]):violations.append([event['step'],event['scene']])
    if sequence!=list(range(1,steps+1)) or violations:raise ValueError(f'Non-training or non-finite updates: {violations[:20]}')
    return {'updates_checked':steps,'train_scene_count':len(allowed),'panel_scenes_checked':len(panel_ids),'development_parent_overlap':0,
            'non_training_updates':0,'max_gradient_norm':max(gradients),'events_sha256':sha(run/'events.jsonl'),
            'weights_sha256':sha(run/'best.pt'),'trainer_sha256':sha(run/'code/train_protocol.py'),'runtime':sys.executable}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True);p.add_argument('--v010',action='store_true')
    p.add_argument('--audit-only',action='store_true');p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();run=ROOT/'runs'/args.run
    out=ROOT/'experiments/results'/('reaudit_'+args.run)
    out.mkdir(exist_ok=True)
    while not (run/'finished.json').exists():
        time.sleep(15)
    panel=read(ROOT/'experiments/results/support_panel_v006/design.json')['scenes']
    report=audit(run,panel)
    (out/'gradient_membership.json').write_text(json.dumps(report,indent=2)+'\n')
    print('audited',report,flush=True)
    if args.audit_only:return
    python=sys.executable
    def execute(group,cmd,done):
        if done.exists():return
        with (out/(group+'.log')).open('a') as log:
            print('starting',group,flush=True)
            subprocess.run([python,'-B',*map(str,cmd)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    execute('real', ['evaluation/v003/score_frozen.py','--model-dir',run/'code','--checkpoint',run/'best.pt','--split','development','--budgets','64','--output',out/'real'],out/'real/summary.json')
    execute('panel',['experiments/v002_support_study/study.py','--model-dir',run/'code','--checkpoint',run/'best.pt','--output',out/'panel','--workers',str(args.workers)],out/'panel/finished.json')
    execute('summary',['experiments/v003_support_report/summarize.py',out/'panel'],out/'panel/summary.csv')
    if args.v010:
        execute('v010_real',['versions/v010/real_check.py','--checkpoint',run/'best.pt','--out',out/'v010_real.json'],out/'v010_real.json')
        execute('v010_native',['versions/v010/paired_frames.py','--checkpoint',run/'best.pt','--out',out/'v010_native','--workers',str(args.workers)],out/'v010_native/summary.json')
    print('finished',args.run,flush=True)

if __name__=='__main__':main()

