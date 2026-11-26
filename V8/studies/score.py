"""Forward-only scoring of registered, independently generated V8 panels."""
import argparse,hashlib,json,os,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from V8.training import bridge
from V8.training.model import predict
from V8.training.public_api import released
from V8.geometry_addback import candidate
from .conditions import V,KINDS,panel,masks,scene_bank,pack,sha,read
SOURCES=('installation','joint','load','unknown')
AXES=('x_mm','y_mm','z_mm','rx_deg','ry_deg','rz_deg')
TOL=np.array([.158004]*3+[.0035938768489664867]*3)
def dump(path,doc):
    t=path.with_name(path.name+'.tmp');t.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');t.replace(path)
def lockonce(path,doc):
    if path.exists():assert doc==read(path),path
    else:dump(path,doc)
def codepaths():
    H=V/'studies'
    return [H/'score.py',H/'conditions.py',H/'variants.py',H/'report_v8.py',V/'generation/plan.jsonl',V/'challenges/plan.jsonl',V/'external_m800/plan.jsonl']
def design(name):
    rec=panel(name);files=codepaths()
    return dict(panel=name,models=sorted({r['model'] for r in rec}),scene_ids=[s['scene_id'] for s in rec],arms_by_role={role:sorted({r['model'] for r in rec if r['role']==role}) for role in sorted({r['role'] for r in rec})},budgets=list(bridge.BUDGETS),profiles=list(masks(name)),conditions=list(KINDS[name]),tolerance=TOL.tolist(),labels=list(SOURCES),axes=list(AXES),groups='same pose and all arrivals in one query fold, all observations used once as a query at each budget/condition/profile',comparison='same newly trained V8 frozen checkpoint; raw V8.training.model.predict versus V8.geometry_addback.candidate.forward. No former weights; no external fits or threshold selection.',seed='V8-study-folds/sid and V8-study-mask/sid/profile/fold; no variant access by selector',true_response='source_off reuses eight native coalitions with identical repeated noise; Shapley labels recomputed after switching one source. Spectral law matched original per-axis mean-square amplitude; changed sample values stay outside public inputs. Local world & internal-link command-only leave observations unchanged, assign nominal shift to unknown target. Common shift applied on observation and nominal keeps original targets.',metrics='source hits, sum abs error, sum squared error per output axis; total conditional and observed equivalents + geodesic attitude; input gate and actual changes. Paired source-response energy, true energy, difference energy, and directional product for each intervention and output. Observed positional error includes independent repeat noise.',files={str(p.relative_to(V)):sha(p) for p in files})
def model_manifest():
    rel=read(V/'training/release.json');p=V/rel['checkpoint']
    if not p.exists():p=V/'training'/Path(rel['checkpoint']).name
    assert p.resolve().is_relative_to((V/'training').resolve()) and sha(p)==rel['checkpoint_sha256']
    return dict(weights=sha(p),release=sha(V/'training/release.json'),candidate={k.name:sha(k) for k in sorted((V/'geometry_addback').glob('*.py'))},runtime={k.name:sha(k) for k in sorted((V/'training').glob('*.py')) if k.name not in ('fit.py','evaluate.py','interface_check.py')})
def init():
    global net
    torch.set_num_threads(1);net=released();net.eval()
def digest_ids(s):return hashlib.sha256(np.ascontiguousarray(s,dtype='<i8').tobytes()).hexdigest()
def moments(d):
    return np.stack(((np.abs(d)<=TOL).sum(0),np.abs(d).sum(0),np.square(d).sum(0)),axis=-1)
def one(arg):
    name,r,sig=arg;src=V/name;sid=r['scene_id'];dest=src/'cells'/f'{sid}.npz'
    if dest.exists():
        with np.load(dest,allow_pickle=False) as z:assert str(z['signature'])==sig
        return sid
    worlds=scene_bank(name,r);original=worlds['nominal'];variants=KINDS[name];profiles=masks(name)
    shape=(len(bridge.BUDGETS),len(profiles),len(variants));n=np.zeros(shape,'int64');selected=np.zeros_like(n);changed=np.zeros_like(n)
    source=np.zeros((*shape,2,4,6,3));total=np.zeros((*shape,2,2,6,3));geodesic=np.zeros((*shape,2,2));worst=np.zeros((*shape,2))
    # Raw per-fold outcomes retain exact no-inferiority decisions, including direction on each axis.
    worse=np.zeros((*shape,4,6),'int64');fold_delta=np.zeros((*shape,2,4,6,3));foldn=np.zeros((*shape,2),'int64');foldgate=np.zeros_like(foldn);foldchanged=np.zeros_like(foldn)
    effect=np.zeros((len(bridge.BUDGETS),len(profiles),4,2,4,2,4));folds={}
    with torch.inference_mode():
        for ib,b in enumerate(bridge.BUDGETS):
            blocks=bridge.subsets(original,b,bridge.stable(sid,'V8-study-folds'))
            assert np.array_equal(np.sort(np.concatenate([q for s,q in blocks])),np.arange(len(original['pose'])))
            for f,(s,q) in enumerate(blocks):
                assert len(s)==b and set(original['pose'][s]).isdisjoint(original['pose'][q]);folds[f'{b}_{f}']=[digest_ids(s),digest_ids(q),len(q)]
                for ip,pr in enumerate(profiles):
                    prev=None;key=bridge.stable(sid,pr,f,'V8-study-mask')
                    for iv,v in enumerate(variants):
                        ix=(ib,ip,iv);sc=worlds[v];p,y=pack(sc,s,q,pr,key)
                        ref=predict(net,p);out=candidate.forward(net,p);gate=bool(candidate.gate(p));different=np.any(ref['parts'].numpy()!=out['parts'].numpy(),axis=(1,2))
                        n[ix]+=len(q);selected[ix]+=int(gate);changed[ix]+=different.sum();foldn[ix+(f,)]=len(q);foldgate[ix+(f,)]=int(gate);foldchanged[ix+(f,)]=different.sum()
                        if not gate:assert all(ref[k].numpy().tobytes()==out[k].numpy().tobytes() for k in ref)
                        if not (torch.equal(ref['parts'][:,:3],out['parts'][:,:3]) and torch.equal(ref['parts'][:,:,3:],out['parts'][:,:,3:])):raise RuntimeError('Named mechanisms/attitude changed')
                        pred=[];pair_metrics=[]
                        for im,obj in enumerate((ref,out)):
                            a=obj['parts'].numpy();t=obj['total'].numpy();e=a-y
                            assert a.shape==(len(q),4,6) and t.shape==(len(q),6) and np.isfinite(a).all() and np.isfinite(t).all()
                            clos=float(abs(t-a.sum(1)).max());assert clos<1e-8;worst[ix+(im,)]=max(clos,worst[ix+(im,)])
                            cell=moments(e);source[ix+(im,)]+=cell;pair_metrics.append(cell);pred.append(a)
                            for j,true in enumerate((y.sum(1),sc['observation'][q])):
                                total[ix+(im,j)]+=moments(t-true)
                                angle=(Rotation.from_rotvec(t[:,3:],degrees=True)*Rotation.from_rotvec(true[:,3:],degrees=True).inv()).magnitude()*180/np.pi
                                geodesic[ix+(im,j)]+=np.square(angle).sum()
                        fold_delta[ix+(f,)]=pair_metrics[1]-pair_metrics[0]
                        d0=abs(pred[0]-y);d1=abs(pred[1]-y)
                        worse[ix]+=(d1>d0).sum(0)
                        if v=='nominal':prev=(pred,y)
                        elif v.startswith('off'):
                            cut=int(v[-1]);true=(prev[1]-y).reshape(-1,4,2,3)
                            assert np.max(np.abs(y[:,cut]))<1e-7
                            for im,a in enumerate(pred):
                                delta=(prev[0][im]-a).reshape(-1,4,2,3)
                                effect[ib,ip,cut,im]+=np.stack([(delta**2).sum((0,3)),(true**2).sum((0,3)),((delta-true)**2).sum((0,3)),(delta*true).sum((0,3))],axis=-1)
    temp=dest.with_name(dest.name+'.tmp.npz')
    np.savez_compressed(temp,n=n,source=source,total=total,geodesic=geodesic,maxclosure=worst,changed=changed,gate=selected,foldn=foldn,foldgate=foldgate,foldchanged=foldchanged,fold_source_moment_delta=fold_delta,source_axis_worse=worse,effect=effect,folds=json.dumps(folds),scene=sid,model=r['model'],role=r['role'],signature=sig)
    temp.replace(dest);return sid
def main():
    a=argparse.ArgumentParser();a.add_argument('panel',choices=KINDS);a.add_argument('--register',action='store_true');a.add_argument('--workers',type=int,default=12);args=a.parse_args()
    name=args.panel;root=V/name;d=design(name);lockonce(root/'SCORE_DESIGN.json',d)
    if args.register:return
    if name!='studies':
        cert=read(root/'DATA_VERIFIED.json');assert cert['installations']==len(panel(name))
    model=model_manifest();sigdoc=dict(model=model,spec=sha(root/'SCORE_DESIGN.json'),source_data=sha((V/'generation/plan.jsonl') if name=='studies' else root/'DATA_VERIFIED.json'))
    lockonce(root/'SCORING_LOCK.json',sigdoc);sig=sha(root/'SCORING_LOCK.json');(root/'cells').mkdir(exist_ok=True)
    begin=time.monotonic()
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        for j,k in enumerate(pool.map(one,[(name,r,sig) for r in panel(name)],chunksize=1),1):print(j,k,flush=True)
    assert model==model_manifest()
    from .report_v8 import summarize
    summarize(name,sig);print('V8 scored in',time.monotonic()-begin,'s',flush=True)
if __name__=='__main__':main()

