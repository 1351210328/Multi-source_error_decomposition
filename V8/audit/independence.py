"""Separately verify that no former installation, seed or special-panel identity was reused."""
import json,hashlib
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parents[1];P=H.parent
KEYS=('scene_id','scene_seed','repeat_seed','noise_seed','target_seed')
def checksets(rows):
    ret={k:{str(r[k]) for r in rows} for k in KEYS}
    assert all(len(v)==len(rows) for v in ret.values())
    return ret
def rowfile(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    paths=[H/'generation/plan.jsonl',H/'challenges/effective_plan.jsonl',H/'external_m800/effective_plan.jsonl']
    prior=[P/'rebuild_v7_20261121/generation/plan.jsonl',P/'total_preserve_20261121/local_native/effective_plan.jsonl',P/'total_preserve_20261121/local_native_confirm/effective_plan.jsonl']
    earlier=P/'rebuild_v7_20261121/external_m800'
    oldm=earlier/'effective_plan.jsonl'
    if not oldm.exists():oldm=earlier/'plan.jsonl'
    if oldm.exists():prior.append(oldm)
    orig=[r for p in prior for r in rowfile(p)];hist={k:{str(r[k]) for r in orig if k in r} for k in KEYS}
    new=[r for p in paths for r in rowfile(p)];now=checksets(new)
    counts={k:len(hist[k]&now[k]) for k in KEYS};assert all(v==0 for v in counts.values())
    core=rowfile(paths[0]);roles=Counter(r['role'] for r in core);models={r['model'] for r in core};held={r['model'] for r in core if r['role']=='heldout_model'};trained={r['model'] for r in core if r['role']=='train'}
    assert not held&trained and len(models)==43 and len(held)==6 and len(trained)==37
    assert all(n==100 for n in Counter(r['model'] for r in core).values())
    d=dict(core_rows=len(core),v8_installations=len(new),historical_installations=len(orig),overlaps=counts,heldout_models=sorted(held),role_count=roles,planned={str(p.relative_to(P)):filehash(p) for p in paths+prior})
    (H/'audit/independence.json').write_text(json.dumps(d,indent=2,sort_keys=True));print(roles,counts)
if __name__=='__main__':main()

