"""Reuse identical archived observations inside the snapshot. Never link to a live original."""
import hashlib,json,os,time
from pathlib import Path
from collections import Counter
S=Path(__file__).resolve().parents[1];O=S.parents[1];p=S/'project'
w=Path('experiments/world_sources_v4/data/physical/standard');prod=Path('production/strict_v1')
manifest={x['physical_id']:x for x in map(json.loads,(O/prod/'freeze_audit_v1/standard4300.jsonl').read_text().splitlines())}
pending={};links=Counter()
for row in map(json.loads,(O/'experiments/world_sources_v4/data/world_manifest.jsonl').read_text().splitlines()):
    if row['collection']!='standard':continue
    f=row['physical_id']
    for g,k,ext in [('data','raw','csv'),('fast_cache','cache_npz','npz'),('fast_cache','fast_cache','json'),('scenes','scenes','json')]:
        if row['digests'][k]!=manifest[f]['digests'][k]:continue
        path=Path(g)/(f+'.'+ext)
        pending[path]=row['digests'][k]
while pending and not (S/'provenance/project_copy_complete').exists():
    for rel,exp in list(pending.items()):
        src=p/w/rel;dst=p/prod/rel
        if dst.exists():del pending[rel];continue
        if not src.is_file():continue
        if src.samefile(O/w/rel) or src.stat().st_size!=(O/prod/rel).stat().st_size:raise ValueError(str(src))
        if hashlib.sha256(src.read_bytes()).hexdigest()!=exp:raise ValueError(str(src))
        dst.parent.mkdir(exist_ok=True,parents=True)
        try:os.link(src,dst);links['files']+=1;links['bytes']+=src.stat().st_size
        except FileExistsError:pass
        del pending[rel]
    if pending:time.sleep(12)
(S/'provenance/internal_deduplication.json').write_text(json.dumps(dict(links),indent=2)+'\n')
