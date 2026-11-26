"""Rerun recoverable strict-corpus jobs after prior per-version native batches have stopped."""
import collections,datetime,json,os,subprocess,time
from pathlib import Path
prod=Path(__file__).resolve().parents[1];root=prod/'strict_v1';logs=root/'logs'
def live(marker):
    if not marker.exists():return False
    pid=int(marker.read_text());proc=Path('/proc')/str(pid)
    if not proc.exists():return False
    try:
        argv=(proc/'cmdline').read_bytes()
        return (b'/launch.sh' in argv or b'python.sh' in argv) and b'production/' in argv
    except FileNotFoundError:return False
def launch(version,shard,count,marker):
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
    log=logs/f'restart_{version}_{shard}_{stamp}.log'
    with log.open('wb') as fh:
        proc=subprocess.Popen([str(prod/version/'launch.sh'),str(shard),str(count)],cwd=prod.parent,stdin=subprocess.DEVNULL,
             stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
    marker.write_text(str(proc.pid));return stamp
events=[];last={}
while not (root/'STOP').exists():
    complete={p.stem for p in (root/'receipts').glob('*.json')}
    if len(complete)>=4305:break
    groups=collections.defaultdict(set)
    for p in (root/'errors').glob('phys*.json'):
        if p.stem in complete:continue
        try:e=json.loads(p.read_text())['error']
        except (OSError,KeyError,json.JSONDecodeError):continue
        if '1% realized mean' in e:groups[('v027_anchor_pool',int(p.stem[-8:],16)%2,2)].add(p.stem)
        elif 'Independent native-cooked geometry collision' in e:groups[('v028_boundary',0,1)].add(p.stem)
    for (version,shard,count),ids in groups.items():
        spec=f'{version}_{shard}';marker=logs/(f'anchor27_{shard}.pid' if version=='v027_anchor_pool' else 'boundary28.pid')
        if live(marker):continue
        if last.get(spec)==sorted(ids):continue
        if os.getloadavg()[0]>95:continue
        stamp=launch(version,shard,count,marker);last[spec]=sorted(ids);events.append(dict(utc=stamp,version=version,shard=shard,eligible=len(ids)))
        (logs/'recovery_events.json').write_text(json.dumps(events,indent=2))
    time.sleep(45)
