"""Real-scene protocol shared by all registered candidate versions."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
PREVIOUS = ROOT / 'evaluation'
sys.path[:0] = [str(PREVIOUS/'v003'), str(ROOT)]
from real_data import ROBOTS, BUDGETS, SEEDS, task_input, frozen_manifest, metrics, v1
from inference.observability import ordered_inputs

PREVIOUS_RUN = 'strict_growth_1200_v012_s41'
SOURCES = ('installation', 'joint', 'payload', 'unknown')
PAPER = PREVIOUS/'v009/selection_references.json'

def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def atomic(p, obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(f'.{p.name}.{os.getpid()}')
    tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,p)

def projected_records(manifest, part):
    """Open only eligible files and extract numeric observations for selected row IDs."""
    selected=defaultdict(dict)
    for robot in ROBOTS:
        sections=manifest[robot]['partitions']
        for identity in sections['pool']+sections[part]:
            name,row=identity.rsplit('#',1)
            selected[name][int(row)]=(robot,identity)
    out=defaultdict(dict)
    hashes=read(PREVIOUS/'v001/manifest.json')['hashes']
    for name,rows in selected.items():
        path=v1.RAW/name
        if digest(path)!=hashes[name]:
            raise ValueError('Metrology source hash mismatch: '+name)
        for enc in ('utf-8-sig','gb18030'):
            try:
                with path.open(encoding=enc,newline='') as stream:
                    for num,r in enumerate(csv.DictReader(stream),2):
                        if num not in rows:continue
                        robot,key=rows[num]
                        angles=list('123456') if '1' in r else [f'a{i}' for i in range(1,7)]
                        pos=np.array([float(r[k]) for k in 'xyz'])
                        actual=np.array([float(r[k+'-real']) for k in 'xyz'])
                        ori=np.array([float(r['TPC_R'+k]) for k in 'xyz']) if robot=='UR5' else None
                        out[robot][key]={'q':np.array([float(r[k]) for k in angles]),'p':pos,'y':actual-pos,'rotvec':ori}
                break
            except UnicodeDecodeError:
                if enc=='gb18030':raise
    return out

def controls(robot,n,seed,part,ids,truth):
    key=f'{robot}_n{n}_s{seed}'
    if part=='test':
        job=PREVIOUS/'locked_final/jobs'/key
        verify=read(job/'commit.json')
        path=job/'results.npz'
        if digest(path)!=verify['sha256'][path.name]:raise ValueError('Changed previous-phase sealed results')
        with np.load(path) as z:
            if list(z['ids'])!=ids or not np.array_equal(z['truth'],truth):raise ValueError('Revalidation queries changed')
            names=['gtpn_single','strong_physical','candidate']+(['gtpn_ensemble'] if n==64 else [])
            pred={('frozen_v012' if k=='candidate' else k):z[k].copy() for k in names}
            return pred,z['total'].copy(),z['parts'].copy(),{str(path.relative_to(ROOT)):digest(path)}
    label=f'gtpn_{n}_seed_{seed}' if robot=='UR5' else f'gtpn_{robot}_{n}_seed_{seed}'
    paths={'gtpn_single':PREVIOUS/'v003/runs'/label/'development.npz',
           'strong_physical':PREVIOUS/'v005/runs/initial_affine_prior'/(key+'.npz'),
           'frozen_v012':PREVIOUS/'v003/runs'/(PREVIOUS_RUN+'_dev')/(key+'.npz')}
    if n==64:paths['gtpn_ensemble']=PREVIOUS/'v006/runs/ensemble_dev'/(key+'.npz')
    pred={};proof={}
    for label,p in paths.items():
        with np.load(p) as z:
            if list(z['ids'])!=ids or not np.array_equal(z['truth'],truth):raise ValueError('Development comparator query mismatch')
            pred[label]=z['pred'].copy()
            if label=='frozen_v012':old=z['total'].copy(),z['parts'].copy()
        proof[str(p.relative_to(ROOT))]=digest(p)
    return pred,*old,proof

def paired_bootstrap(candidate, reference, group_ids):
    """Same 10,000 paired support/pose resamples and seed as the first frozen real study."""
    groups,inverse=np.unique(group_ids,return_inverse=True)
    count=np.bincount(inverse);g=len(groups);rng=np.random.default_rng(79191)
    selected=rng.integers(len(candidate),size=(10000,len(candidate)))
    pose_count=rng.multinomial(g,np.ones(g)/g,size=10000)
    def draw(errors):
        a=np.stack([np.bincount(inverse,weights=np.abs(e).mean(1)) for e in errors])
        return np.einsum('bg,bg->b',a[selected].mean(1),pose_count)/(pose_count@count)
    ca,co=draw(candidate),draw(reference)
    ratio=ca/co
    return {'candidate_macro_mae_mm':float(np.mean(np.abs(candidate))),
            'reference_macro_mae_mm':float(np.mean(np.abs(reference))),
            'ratio':float(np.mean(np.abs(candidate))/np.mean(np.abs(reference))),
            'ratio_upper95':float(np.quantile(ratio,.95)),
            'difference_ci95_mm':np.quantile(ca-co,[.025,.975]).tolist(),
            'candidate_ci95_mm':np.quantile(ca,[.025,.975]).tolist(),
            'n_query_records':len(inverse),'n_pose_groups':g,'n_support_draws':len(candidate)}
