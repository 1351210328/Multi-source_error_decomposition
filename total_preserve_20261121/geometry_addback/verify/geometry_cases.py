"""Reproduce the two-fold public episodes and native source switches of the frozen panels."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
H=Path(__file__).resolve().parent
D=H.parents[1];P=D.parent;R=P/'rebuild_v7_20261121';OLD=D/'guard'
sys.path[:0]=[str(P),str(OLD),str(R/'studies')]
import domain_audit as wide
from rebuild_v7_20261121.training import bridge
from rebuild_v7_20261121.studies.variants import source_off

PROFILES=('position_only','mixed','scene_hidden','full','orientation_hidden','load_hidden','onsite_known','onsite_groups')
BANKS=('local_native','local_native_confirm')

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8').tobytes()).hexdigest()
def specs():
    cases=wide.spec_list()
    for bank in BANKS:
        with (D/bank/'effective_plan.jsonl').open() as f:
            rows=[json.loads(l) for l in f]
        rows=[r for r in rows if r['role']=='test']
        assert len(rows)==12 and len(set(r['model'] for r in rows))==6
        cases.extend((bank,r) for r in rows)
    return cases

def narrow(bank,r):
    sid=r['scene_id'];root=D/bank
    rob=read(root/'models'/f'{r["model"]}.json')
    meta=read(root/'scenes'/f'{sid}.json')
    with np.load(root/'arrays'/f'{sid}.npz',allow_pickle=False) as z:
        arr={k:z[k] for k in z.files}
    base=bridge.make_scene(arr,meta,rob)
    scenes=[('base',base)]+[(f'off{i}',bridge.make_scene(*source_off(arr,meta,i),rob)) for i in range(4)]
    for b in bridge.BUDGETS:
        folds=bridge.subsets(base,b,bridge.stable(sid,'local-native-evaluation'))
        assert np.array_equal(np.sort(np.concatenate([q for s,q in folds])),np.arange(len(base['pose'])))
        for fi,(s,q) in enumerate(folds):
            assert set(base['pose'][s]).isdisjoint(base['pose'][q])
            for profile in PROFILES:
                for variant,scene in scenes:
                    pack,y=bridge.episode(scene,s,q,'scene_hidden' if profile.startswith('onsite_') else profile,bridge.stable(sid,'local_mask_v1'))
                    if profile.startswith('onsite_'):
                        pack['angle_mask'].zero_()
                        pack['observed'][:,3:]=0
                        if profile=='onsite_groups':
                            for side in ('support','query'):
                                for k in ('kg','kg_mask','com','com_mask'):pack[side][k].zero_()
                    yield b,fi,s,q,profile,variant,pack,y

def episodes(fam,r):
    return narrow(fam,r) if fam in BANKS else wide.enumerate_case(fam,r)

def set_up():
    torch.set_num_threads(1)

