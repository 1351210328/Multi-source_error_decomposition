"""V8-only generation and scoring manifests, committed separately by role."""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import numpy as np
from .bridge import make_scene, PROFILES, BUDGETS, stable

R=Path(__file__).resolve().parents[1]
G=R/'generation'
T=R/'training'
EXPECTED={'train':2590,'development':370,'calibration':370,'test':370,'heldout_model':600}
PLAN_SHA='9755e58b8aafeaf47e74e05c80f6d28cb210b599de9552bdf5bdcb005018bf09'
HELD={'denso_cobotta_pro900','fanuc_m900ib280','fanuc_m900ib400l','kawasaki_rs013n','ur30','yaskawa_nhc12'}
RUNTIME=('__init__.py','acquisition_evidence.py','bounded.py','bridge.py','data.py','feedback_evidence.py','geometry.py','link_residual.py','mechanics.py','model.py','public_api.py','support_dispersion.py')

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    f=p.with_suffix(f'.{os.getpid()}.tmp')
    f.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    f.replace(p)

@lru_cache(None)
def plans():
    file=G/'plan.jsonl'
    if sha(file)!=PLAN_SHA:
        raise ValueError('V8 split plan digest differs from preregistration')
    items=[json.loads(l) for l in file.read_text().splitlines()]
    roles=Counter(r['role'] for r in items)
    groups={role:{r['model'] for r in items if r['role']==role} for role in EXPECTED}
    if roles!=EXPECTED or len({r['scene_id'] for r in items})!=4300:
        raise ValueError('Non-unique or incomplete scene plan')
    if groups['heldout_model']!=HELD or groups['train']&HELD or len(groups['train'])!=37:
        raise ValueError('Unexpected held-out robot types')
    if any(groups[k]!=groups['train'] for k in ('development','calibration','test')):
        raise ValueError('Unmatched development/evaluation robot catalog')
    return items

def split(role):
    return [r for r in plans() if r['role']==role]

def role_lock(role):
    return T/('data_lock.json' if role=='train' else f'locks/{role}.json')

def seal(role='train'):
    rows=split(role)
    ready=G/f'{role}_VERIFIED.json'
    accepted=G/f'accepted_{role}.jsonl'
    if not ready.is_file() or not accepted.is_file():
        raise FileNotFoundError(f'Waiting for V8 generation and independent validation for {role}')
    records=[json.loads(l) for l in accepted.read_text().splitlines()]
    lookup={r['scene_id']:r for r in records}
    if len(records)!=len(rows) or set(lookup)!={r['scene_id'] for r in rows}:
        raise ValueError('Accepted scene/plan mismatch')
    rows_total=0;digests={}
    for r in rows:
        sid=r['scene_id'];a=lookup[sid];p=G/'receipts'/f'{sid}.json';sig=sha(p)
        if a['role']!=role or a['model']!=r['model'] or a['receipt_sha256']!=sig:
            raise ValueError(('Receipt provenance mismatch',sid))
        rc=read(p)
        if rc['rows']!=a['rows'] or rc['role']!=role or rc['scene_id']!=sid or rc['model']!=r['model']:
            raise ValueError(('Invalid committed row count/role',sid))
        rows_total+=int(a['rows']);digests[sid]=sig
    out=dict(corpus='V8 independently regenerated',role=role,installs=len(rows),rows=rows_total,plan_sha256=PLAN_SHA,accepted_sha256=sha(accepted),verified_sha256=sha(ready),models=sorted({r['model'] for r in rows}),receipts=digests)
    lock=role_lock(role)
    if lock.exists() and read(lock)!=out:
        raise ValueError(f'Previously sealed {role} split differs')
    save(lock,out)
    return out

def load(rec):
    sid=rec['scene_id']
    spec=read(G/'scenes'/(sid+'.json'))
    robot=read(G/'models'/(rec['model']+'.json'))
    if not (G/'receipts'/(sid+'.json')).is_file():
        raise ValueError('Missing V8 receipt '+sid)
    with np.load(G/'arrays'/(sid+'.npz'),allow_pickle=False) as z:
        return make_scene(z,spec,robot)

def profile(rec,epoch=0):
    return PROFILES[(stable(rec['model'],'profile')+int(rec['instance_index'])+epoch)%len(PROFILES)]

def budget(rec,epoch):
    return BUDGETS[(stable(rec['model'],rec['scene_id'],'budget')+epoch)%len(BUDGETS)]

def deployed_digest():
    folder=R/'geometry_addback'
    return {str(p.relative_to(R)):sha(p) for p in sorted(folder.glob('*.py'))}

