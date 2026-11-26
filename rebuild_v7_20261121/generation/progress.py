"""Display accepted scene/row counts. Estimate throughput only after real completions."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,time
H=Path(__file__).resolve().parent
files=list((H/'receipts').glob('*.json'))
rows=Counter();scenes=Counter();times=[]
for path in files:
    data=json.loads(path.read_bytes());role=data['role'];scenes[role]+=1;rows[role]+=data['rows'];times.append(path.stat().st_mtime)
now=time.time();start=H/'logs/predecessor_snapshot.sha256'
elapsed=(now-start.stat().st_mtime) if start.exists() else None
report={'utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),'receipts':len(files),'rows':sum(rows.values()),
    'role_scenes':dict(scenes),'role_rows':dict(rows),'unresolved':len(list((H/'errors').glob('*.json'))),
    'snapshot_gate_open':start.exists(),'elapsed_full_minutes':round(elapsed/60,1) if elapsed is not None else None}
if elapsed and elapsed>300 and len(times)>1:
    window=min(600,elapsed);recent=sum(now-window<=t<=now for t in times)
    report['scenes_per_minute_recent']=round(60*recent/window,2)
    if recent>5:report['estimated_remaining_minutes_at_recent_rate']=round((4300-len(files))*window/recent/60,1)
print(json.dumps(report))

