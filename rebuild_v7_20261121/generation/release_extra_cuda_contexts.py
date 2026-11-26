"""One-off rolling replacement of native workers launched before GPU3 was hidden."""
import time,psutil,subprocess,json
from pathlib import Path
H=Path(__file__).resolve().parent
def entries():
    rows=[]
    for f in (H/'logs').glob('worker_*.pid'):
        slot=int(f.stem.split('_')[1]);pid=int(f.read_text())
        try:
            p=psutil.Process(pid);cmd=p.cmdline()
            if not any('isaac-sim/python.sh' in arg for arg in cmd) or not any('generate_world.py' in arg for arg in cmd):continue
            rows.append((slot,pid,p.environ().get('CUDA_VISIBLE_DEVICES')))
        except psutil.Error:pass
    return sorted(rows)
def output(event,**items):print(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),event=event,**items)),flush=True)
remaining={(s,p) for s,p,devices in entries() if devices!='0,1,2'}
output('initial_legacy_workers',count=len(remaining))
while remaining:
    active=entries()
    remaining&={(s,p) for s,p,devices in active}
    if not remaining:break
    if not any(devices=='0,1,2' and (H/'control'/f'warm_{s}.json').exists() for s,p,devices in active):
        time.sleep(20);continue
    # Keep capacity while replacing only workers belonging to this experiment.
    limit=max(1,min(3,len(active)//5))
    chosen=sorted(remaining)[:limit]
    for s,p in chosen:(H/'control'/f'retire_{s}').touch()
    output('planned_drain',workers=chosen,active_count=len(active))
    while any((s,p) in chosen for s,p,d in entries()):time.sleep(10)
    time.sleep(55)
output('legacy_contexts_released')

