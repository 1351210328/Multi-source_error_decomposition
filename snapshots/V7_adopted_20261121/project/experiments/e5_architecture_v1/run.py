"""E5 matched ablations extending clean_controls_v1, virtual development only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CONTROL=ROOT/'experiments/clean_controls_v1'
sys.path.insert(0,str(CONTROL));import run as controls
FULL='clean_components_full_s29'
ARMS={'clean_e5_linear_mechanism_s29':(CONTROL/'v009',['--no-nonlinear']),
      'clean_e5_no_set_context_s29':(HERE/'context_off',[])}

def execute(name):
    source,extra=ARMS[name]
    common=['--source',source,'--cohort',controls.COHORT,'--run',name,'--steps','1600',
            '--validate-every','400','--val-scenes','10','--queries','16','--threads','1','--seed','29',
            '--lr','.00065','--scene-block','3','--support-pair-probability','.35','--fixed-direct']
    controls.execute('train_protocol.py',common+extra,ROOT/'logs'/(name+'.log'))
    audit=controls.verify_completed(ROOT/'runs'/name)
    (HERE/(name+'_audit.json')).write_text(json.dumps(audit,indent=2)+'\n')
    out=ROOT/'experiments/results'/(name+'_development')
    controls.execute('virtual_eval.py',['--cohort',controls.COHORT,'--checkpoint',ROOT/'runs'/name/'best.pt',
        '--output',out,'--split','development','--frames','scene','actual_base','--profiles','full','position_only','mixed',
        '--budgets','16','64','--seeds','17','29','41','53','67','--queries','16','--max-scenes','16'],
        ROOT/'logs'/(name+'_development.log'))
    return name

def matched_train(base,other):
    def events(run):
        return [json.loads(line) for line in (ROOT/'runs'/run/'events.jsonl').open() if '"kind": "train"' in line]
    fields=('step','scene','frame','profile','support','unique_support_poses','mechanism_extension')
    left=events(base);right=events(other)
    assert len(left)==len(right)==1600
    if any([a[f] for f in fields]!=[b[f] for f in fields] for a,b in zip(left,right)):raise ValueError('Condition or scene changed between arms')
    return hashlib.sha256(json.dumps([[r[f] for f in fields] for r in left],separators=(',',':')).encode()).hexdigest()

if __name__=='__main__':
    assert Path(sys.prefix).name=='genshin'
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name in pool.map(execute,ARMS):print('completed',name,flush=True)
    runs=[FULL,*ARMS]
    out=ROOT/'experiments/results'
    controls.execute('ablation_report.py',['--runs',*[out/(n+'_development') for n in runs],'--output',HERE/'comparison.json'],HERE/'comparison.log')
    training={n:matched_train(FULL,n) for n in ARMS}
    result=json.loads((HERE/'comparison.json').read_bytes());n=result['matched_episodes']
    if any(k!=n for k in result['coverage_by_method'].values()):raise ValueError('Missing paired evaluations')
    (HERE/'matched_design.json').write_text(json.dumps({'training_steps':1600,'matched_training_sha256':training,
        'paired_development_tasks':n,'heldout_installations':result['scene_count'],'runtime':sys.executable},indent=2)+'\n')

