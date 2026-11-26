"""Print a compact, read-only snapshot of the V8 run."""
from collections import Counter
from pathlib import Path
import json,time
H=Path(__file__).resolve().parent
def last_json(path):
    if not path.is_file():return {}
    with path.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-18000))
        rows=f.read().splitlines()
        for row in reversed(rows):
            try:return json.loads(row)
            except (ValueError,UnicodeDecodeError):pass
    return {}
def main():
    g=H/'generation';r=list((g/'receipts').glob('*.json'));errs=list((g/'errors').glob('*.json'))
    stamp=last_json(g/'logs/resource_events.jsonl')
    checks=[('native',g/'audit.json'),('training',H/'training/COMPLETE.json'),('weights',H/'training/release.json'),('real',H/'real/results/COMPLETE.json'),('benchmark',H/'benchmarks/RESULTS.json'),('paired',H/'studies/COMPLETE.json'),('m800',H/'external_m800/COMPLETE.json'),('local',H/'challenges/COMPLETE.json'),('all',H/'COMPLETE.json')]
    print(json.dumps(dict(time=time.strftime('%H:%M:%S'),scenes=len(r),open_physical_rejections=len(errs),dispatch=stamp.get('kind'),workers=stamp.get('workers'),verified=[p.name.split('_VERIFIED')[0] for p in g.glob('*_VERIFIED.json')],epochs=len(list((H/'training/ledger').glob('e*_training.json'))),complete=[k for k,p in checks if p.is_file()])))
if __name__=='__main__':main()

