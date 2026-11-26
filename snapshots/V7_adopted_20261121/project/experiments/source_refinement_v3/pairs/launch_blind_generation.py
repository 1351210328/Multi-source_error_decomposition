"""Prepare blind interventions only after their fresh native base scenes have closed."""
import json, subprocess, time
from pathlib import Path
from freeze_design import HERE,ROOT,FRESH,VARIANTS,save,txt,read,digest
def main():
    d=read(HERE/'design.json');bases={r['parent'] for r in d['roles'] if r['role']=='blind'}
    def result(k):return next((q for q in ('receipts','errors') if (FRESH/q/(k+'.json')).exists()),None)
    while not all(result(k) for k in bases):
        time.sleep(9)
    live={k:read(FRESH/'receipts'/(k+'.json')) for k in bases if result(k)=='receipts'}
    rows=[]
    for x in d['stimuli']:
        p=x['paired_parent_id']
        if x['role']!='blind' or p not in live:continue
        v=dict(x,paired_parent_sha256=live[p]['dataset']['sha256'],paired_parent_scene_sha256=live[p]['scene_sha256'])
        rows.append(v)
    txt(VARIANTS/'plans/blind.jsonl',''.join(json.dumps(x)+'\n' for x in rows))
    save(HERE/'fresh_base_status.json',dict(planned=len(bases),accepted=len(live),rejected={k:read(FRESH/'errors'/(k+'.json'))['error'] for k in bases if k not in live},
          scope='native quality and numerical/collision acceptance only; no predictor',blind_plan_sha256=digest(VARIANTS/'plans/blind.jsonl')))
    jobs=[]
    for k in range(4):
        log=VARIANTS/'logs'/f'blind_{k}.log';out=log.open('a')
        jobs.append(subprocess.Popen(['bash',str(HERE/'launch_native.sh'),'blind',str(k),'4',str((k%2)*2)],stdout=out,stderr=subprocess.STDOUT,cwd=ROOT))
        (VARIANTS/'logs'/f'blind_{k}.pid').write_text(str(jobs[-1].pid)+'\n')
    codes=[j.wait() for j in jobs]
    if any(codes):raise RuntimeError('A native worker returned an error '+str(codes))
if __name__=='__main__':main()

