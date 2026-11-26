"""Freeze the design, without opening any prior scene, support sample or label."""
from pathlib import Path
from hashlib import sha256
import json
H=Path(__file__).resolve().parent
registry=json.loads((H/'native/registry.json').read_bytes())
held={'denso_cobotta_pro900','fanuc_m900ib280','fanuc_m900ib400l','kawasaki_rs013n','ur30','yaskawa_nhc12'}
keys=sorted(m['key'] for m in registry['models'])
assert len(keys)==len(set(keys))==43 and held<=set(keys)
def draw(*args):
    return sha256(('/'.join(['world-V8-native-independent-20261121-r1',*map(str,args)])).encode()).hexdigest()
rows=[]
for key in keys:
    order=sorted(range(100),key=lambda i:draw('split',key,i))
    for rank,i in enumerate(order):
        role='heldout_model' if key in held else 'train' if rank<70 else 'development' if rank<80 else 'calibration' if rank<90 else 'test'
        sid='w8_'+draw('installation',key,i)[:24]
        rec=dict(scene_id=sid,physical_instance_id=sid,parent_fixed_scene_id=sid,model=key,model_key=key,instance_index=i,role=role,
            activation='sealed-until-final' if role in ('test','heldout_model') else role)
        for name in ('scene','noise','repeat','target'):
            rec[name+'_seed']=int(draw(name,key,i)[:15],16)
        rec['physical_spec_sha256']=draw('spec',key,i)
        rec['evaluation_splits']={'role':role}
        rows.append(rec)
txt=''.join(json.dumps(a,sort_keys=True)+'\n' for a in rows)
path=H/'plan.jsonl'
if path.exists() and path.read_text()!=txt:raise ValueError('Changed data design')
if not path.exists():path.write_text(txt)
print('plan',len(rows),sha256(txt.encode()).hexdigest())

