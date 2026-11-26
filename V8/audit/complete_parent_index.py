"""Backfill the verifiable historical scene-seed list from the already frozen historical plan."""
from pathlib import Path
import json,hashlib,os
v=Path(__file__).resolve().parents[1]
p=v/'protocol'
f=p/'generation_parent_fingerprints.json'
st=p/'generation_independence.json'
old=json.loads(f.read_bytes())
proof=json.loads(st.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(f.read_bytes())==proof['parent_integrity_sha256']
if 'scene_seeds' not in old:
    hist=(v.parent/'rebuild_v7_20261121/generation/plan.jsonl').read_bytes()
    assert sha(hist)==old['prior_plan_sha256']
    seeds=sorted(json.loads(x)['scene_seed'] for x in hist.splitlines() if x)
    assert len(set(seeds))==len(seeds)==4300
    for file in (f,st):
        b=p/(file.stem+'_before_seed_index.json')
        assert not b.exists()
        b.write_bytes(file.read_bytes())
    old['scene_seeds']=seeds
    def write(file,val):
        tmp=file.with_suffix('.amend')
        tmp.write_text(json.dumps(val,sort_keys=True,indent=2)+chr(10))
        os.replace(tmp,file)
    write(f,old)
    proof['previous_parent_integrity_sha256']=proof['parent_integrity_sha256']
    proof['parent_integrity_sha256']=sha(f.read_bytes())
    proof['index_note']='Added the 4300 historical scenario seeds from the original SHA-verified historical plan; original historical array digests, CSV digests and plan digest are unchanged.'
    write(st,proof)
    print('Backfilled 4300 original seeds; historical plan hash, data hashes and original certificates retained.')

