"""Paired attribution test of a locked forward on independent local-native installations."""
from pathlib import Path
import csv,hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
H=Path(__file__).resolve().parent
D=H.parents[1];P=D.parent;R=P/'rebuild_v7_20261121';G=D/'local_native_confirm'
sys.path[:0]=[str(P),str(R/'studies')]
from variants import source_off
from rebuild_v7_20261121.training.bridge import make_scene,subsets,stable,episode,BUDGETS
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
from total_preserve_20261121.physical.envelope_max_forward import forward
PROFILES=('position_only','mixed','scene_hidden','full','orientation_hidden','load_hidden','onsite_known','onsite_groups')
SOURCE=('installation','joint','load','unknown')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def specs():
    rows=[json.loads(l) for l in (G/'effective_plan.jsonl').read_text().splitlines()];rows=[r for r in rows if r['role']=='test']
    assert len(rows)==12 and len(set(r['model'] for r in rows))==6
    return rows
def register():
    files=[Path(__file__), D/'physical/envelope_max_release/frozen.sha256',D/'physical/envelope_max_release/policy.json',D/'physical/envelope_max_forward.py',D/'physical/field_gate.py',G/'COMPLETE.json',G/'DESIGN.json',G/'effective_plan.jsonl',R/'studies/variants.py',D/'cache_local.py']
    doc={'installs':[r['scene_id'] for r in specs()],'budgets':list(BUDGETS),'profiles':list(PROFILES),'source_switches':list(SOURCE),'fold_seed':'training.bridge.stable(sid,local-native-evaluation)','mask_seed':'training.bridge.stable(sid,local_mask_v1)','derivation':'native eight physical coalition states, Shapley recomputation via original studies.variants.source_off, known changed parameters set to zero in observed slots, same condition/noise draws and support records','sets':['all','at least one of the two candidate outputs changes on this query'],'metrics':['own true-normalized residual','off-target true-normalized residual','full matrix true-normalized residual','absolute deviation of projected gain from one','discrepancy of changed-output response energy share from reference'], 'sufficient_statistics':['pred squared norm','true squared norm','difference squared norm','inner product'],'files':{str(x.relative_to(P)):sha(x) for x in files}}
    target=H/'DESIGN.json'
    if target.exists():assert read(target)==doc
    else:target.write_text(json.dumps(doc,indent=2)+'\n')
def init():
    global net
    torch.set_num_threads(1);net=released()
def get(scene,sid,s,q,p):
    pack,y=episode(scene,s,q,'scene_hidden' if p.startswith('onsite_') else p,stable(sid,'local_mask_v1'))
    if p.startswith('onsite_'):
        pack['angle_mask'].zero_();pack['observed'][:,3:]=0
        if p=='onsite_groups':
            for block in ('support','query'):
                for k in ('kg','kg_mask','com','com_mask'):pack[block][k].zero_()
    v=predict(net,pack);w=forward(net,pack)
    assert torch.equal(v['parts'][:,:3],w['parts'][:,:3]) and torch.equal(v['parts'][:,:,3:],w['parts'][:,:,3:])
    assert torch.equal(v['total'][:,3:],w['total'][:,3:]) and (w['parts'].sum(1)-w['total']).abs().max().item()<1e-8
    return v['parts'].numpy(),w['parts'].numpy(),y.numpy()
def one(r):
    sid=r['scene_id'];dst=H/'cells'/f'{sid}.npz'
    if dst.exists():return sid
    robot=read(G/'models'/f'{r["model"]}.json');meta=read(G/'scenes'/f'{sid}.json')
    with np.load(G/'arrays'/f'{sid}.npz',allow_pickle=False) as z:arr={k:z[k] for k in z.files}
    sc=make_scene(arr,meta,robot);alts=[make_scene(*source_off(arr,meta,i),robot) for i in range(4)]
    stat=np.zeros((6,8,4,2,2,4,2,4));n=np.zeros((6,8,4,2),np.int64);folds={}
    # dims: budget, mask, intervened, population, model, output, pos/angle, sufficient moments
    with torch.inference_mode():
        for ib,b in enumerate(BUDGETS):
            cases=subsets(sc,b,stable(sid,'local-native-evaluation'))
            assert np.array_equal(np.sort(np.concatenate([q for s,q in cases])),np.arange(len(sc['pose'])))
            for fi,(s,q) in enumerate(cases):
                assert set(sc['pose'][s]).isdisjoint(sc['pose'][q])
                folds[f'{b}_{fi}']=[ah(s),ah(q),len(q)]
                for ip,p in enumerate(PROFILES):
                    old,new,true=get(sc,sid,s,q,p)
                    for i,a in enumerate(alts):
                        old0,new0,true0=get(a,sid,s,q,p)
                        assert np.max(np.abs(true0[:,i]))<1e-7
                        active=(np.any(new!=old,axis=(1,2))|np.any(new0!=old0,axis=(1,2)))
                        truth=(true-true0).reshape(-1,4,2,3)
                        for g,sel in enumerate((slice(None),active)):
                            y=truth[sel];n[ib,ip,i,g]+=len(y)
                            for m,v in enumerate((old-old0,new-new0)):
                                d=v.reshape(-1,4,2,3)[sel]
                                stat[ib,ip,i,g,m]+=np.stack([(d*d).sum((0,3)),(y*y).sum((0,3)),((d-y)**2).sum((0,3)),(d*y).sum((0,3))],axis=-1)
    tmp=dst.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,n=n,stat=stat,model=r['model'],folds=json.dumps(folds),scene=sid,design=sha(H/'DESIGN.json'));tmp.replace(dst)
    return sid
def main():
    register();(H/'cells').mkdir(exist_ok=True)
    with ProcessPoolExecutor(12,initializer=init) as pool:
        for sid in pool.map(one,specs()):print(sid,flush=True)
if __name__=='__main__':main()

