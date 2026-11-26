"""Bindings shared by the worker and scorer. Preserve the main release and sealed plan."""
from pathlib import Path
import hashlib
import json
import datetime

H=Path(__file__).resolve().parent
R=H.parent
def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()
def load(path):
    return json.loads(Path(path).read_bytes())
def write(path,doc):
    path=Path(path)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)
def plans():
    return [json.loads(v) for v in (H/'plan.jsonl').read_text().splitlines()]
def guard():
    design=load(H/'DESIGN.json')
    if sha(H/'plan.jsonl')!=design['plan_sha256'] or sha(R/'generation/plan.jsonl')!=design['main_plan_sha256']:raise RuntimeError('Plan fingerprint mismatch')
    lock=load(H/'SOFTWARE_LOCK.json')
    for key,value in lock.items():
        if sha(H/key)!=value:raise RuntimeError('Changed external-study release file '+key)
    upstream=load(H/'upstream.json')
    for rel,value in upstream.items():
        if rel.startswith('rebuild_v7_20261121/generation/native/') and sha(R.parent/rel)!=value:
            raise ValueError('Reconcile main and external generation source before scoring: '+rel)
    cb=load(R/'training/COMPLETE.json');release=load(R/'training/release.json')
    assert cb['real_tasks']==240 and {'test','heldout_model'}<=set(cb['completed_roles'])
    for name in ('training/release.json',release['checkpoint']):
        if cb['files'][name]!=sha(R/name):raise ValueError('Frozen training digest mismatch '+name)
    if cb['checkpoint_sha256']!=release['checkpoint_sha256'] or sha(R/release['checkpoint'])!=release['checkpoint_sha256']:raise ValueError('Frozen checkpoint checksum')
    st=load(R/'studies/receipt.json')
    if not st:raise ValueError('Missing completed main study results')
    return R/release['checkpoint']
def receipts():
    rows=plans();assert len(rows)==6 and len(set(r['scene_id'] for r in rows))==6
    seen=set(); total=0
    for r in rows:
        sid=r['scene_id'];p=H/'generated/receipts'/(sid+'.json')
        doc=load(p)
        assert doc['scene_id']==sid and doc['model']==r['model'] and doc['role']=='supplement_test_only'
        assert doc['frame']=='world' and doc['rows']>=1000
        for nm in ('independent_collision','native'):
            assert doc[nm]
        for rel,d in doc['sha256'].items():
            target=(H/'generated'/rel).resolve()
            if not target.is_relative_to((H/'generated').resolve()) or sha(target)!=d:raise ValueError('Generated file checksum '+rel)
        total+=doc['rows'];seen.add(sid)
    assert seen=={p.stem for p in (H/'generated/receipts').glob('*.json')}
    return total
def stamp(status,extra):
    required=['DESIGN.json','plan.jsonl','native/registry.json','SOFTWARE_LOCK.json','RESULTS.md','logs/usd_precheck.log','logs/collision_precheck.log']
    if status=='passed':
        receipts()
        required += ['qualification/PASSED.json','scores.json',*['generated/receipts/'+p['scene_id']+'.json' for p in plans()]]
    else:
        required+=['qualification/FAILED.json']
    result={'status':status,'model':'FANUC M-800/60-20B','design_installations':6,'primary_profile':'position_only',
        'created_at':datetime.datetime.now().astimezone().isoformat(),'main_training_complete_sha256':sha(R/'training/COMPLETE.json'),
        'main_studies_receipt_sha256':sha(R/'studies/receipt.json'),'checksum':{p:sha(H/p) for p in required},**extra}
    write(H/'COMPLETE.json',result)
    return result
