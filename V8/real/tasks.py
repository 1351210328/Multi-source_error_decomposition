"""Immutable same-workspace real-data tasks. Query labels are returned only to the scorer."""
from functools import lru_cache
from pathlib import Path
from itertools import product
import hashlib,json
import numpy as np
from .registered.v003 import real_data
from .registered.external import kr300,protocol
from .registered.external.inputs import validate_inputs
H=Path(__file__).resolve().parent
BUDGETS=(8,16,32,64)
SEEDS=(17,29,41,53,67)
SITES=('UR5','R2700','R3100','R3330','W1','W2')
MODES=('local_known','local_masked','local_unlabelled','middle_mass_transfer')

def cases():
    return [(a,b,se,m) for a,b,se in product(SITES,BUDGETS,SEEDS) for m in (MODES if a.startswith('W') else ('local',))]
def key(a,b,se,m):
    return f'w{a[-1]}_{m}_n{b}_s{se}' if a.startswith('W') else f'{a}_n{b}_s{se}'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<19),b''):h.update(chunk)
    return h.hexdigest()
@lru_cache(None)
def internal():
    meta=json.loads((H/'registered/v001/manifest.json').read_bytes())
    for n,f in meta['hashes'].items():
        if sha(H/'raw/internal'/n)!=f:raise ValueError(f"Internal metrology checksum: {n}")
    return real_data.frozen_manifest(),real_data.read_records()

def project(a,b,se,m):
    pairs=None
    if a.startswith('W'):
        if m not in MODES:raise ValueError(m)
        db=kr300.data();ws=int(a[-1]);s=np.asarray(protocol.choose_support(db,ws,b,se,m));q=protocol.query_ids(db,ws,m)
        if not np.all(db['ws'][s]==ws) or not np.all(db['ws'][q]==ws):raise ValueError('Workspace changed')
        if set(db['group'][s])&set(db['group'][q]):raise ValueError('Support/query pose overlap')
        public=validate_inputs(db,s,q,m);truth=(db['observed']-db['nominal'])[q]
        group=db['group'][q];keep=~np.isin(db['mass'][q],(4.,120.)) if m=='middle_mass_transfer' else np.ones(len(q),bool)
        pp=protocol.pair_ids(db,q);kk=min(pp) if m=='middle_mass_transfer' else max(pp)
        ix={int(r):i for i,r in enumerate(q)};pairs=np.array([(ix[int(l)],ix[int(r)]) for l,r in pp[kk]],dtype=int)
    else:
        db,records=internal();meta=db[a];s=meta['support_order'][str(se)][:b];q=meta['partitions']['test']
        if set(meta['group_id'][i] for i in s)&set(meta['group_id'][i] for i in q):raise ValueError('Support/query pose overlap')
        public=real_data.task_input(a,s,q,records[a]);truth=np.stack([records[a][k]['y'] for k in q])
        group=np.arange(len(q));keep=np.ones(len(q),bool)
    public['scene']['coordinate_system']['output_frame']='world'
    public['scene'].pop('installation_rotation_wxyz',None)
    if not a.startswith('W') or m=='local_unlabelled':
        for r in public['support']+public['query']:r['load_group_observed']=False
    if any(any(k in r for k in ('total_position_error_mm','actual_orientation_wxyz','measured_position_mm','contributions')) for r in public['query']):
        raise ValueError('Private information in query')
    return public,truth,np.asarray(s),np.asarray(q),np.asarray(group),keep,pairs

def fingerprint(public,s,q,truth):
    # Canonical public JSON hash, independent of Python dictionaries' insertion order.
    h=hashlib.sha256(json.dumps(public,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
    h.update(json.dumps([s.tolist(),q.tolist()],ensure_ascii=False).encode());h.update(np.ascontiguousarray(truth,dtype='<f8').tobytes());return h.hexdigest()

