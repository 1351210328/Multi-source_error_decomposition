"""Cache-aware frozen same-query comparison for world-frame estimators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world,BUDGETS
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import FrozenScenePredictor
from experiments.source_identification_v6.sentinel_field.universal.generic_gate import support_context,proposal,replace_position
V6=HERE.parent/'mechanics/load_gate';V4=ROOT/'experiments/world_sources_v4/model'
BASE=HERE.parent/'evaluation';TYPE=HERE.parent/'sentinel_field/universal'
LIMIT=np.array([.1580035493562464]*3+[.0035938768489664867]*3)
SEED=701199
KEYS=('single','source_full','joint','whole')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,r):
    t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(r,allow_nan=False,indent=2));t.replace(p)
def blinded(pub):
    scene=pub['scene'];robot=dict(scene['robot_nominal']);robot.pop('robot_model',None)
    return dict(pub,scene=dict(scene,robot_nominal=robot))
def init():
    global HEAD,LOAD,QUAL
    torch.set_num_threads(1)
    HEAD=FrozenScenePredictor(V4/'best.pt').model
    LOAD=FrozenScenePredictor(V6/'best.pt').model
    QUAL=type(LOAD).forward.__globals__['qualifies']
def source_score(parts,y):
    e=parts-y;ok=np.abs(e)<=LIMIT;all_s=ok.all(1)
    return (ok.sum(0),ok.reshape(-1,4,2,3).all(3).sum(0),all_s.sum(0),all_s.reshape(-1,2,3).all(2).sum(0))
def total_score(t,y):
    raw=(t-y).reshape(-1,2,3);norm=np.linalg.norm(raw,axis=2)
    return np.stack((norm.sum(0),np.square(norm).sum(0)),axis=-1),np.square(raw.reshape(-1,6)).sum(0)
def one(spec):
    role,sid,_,profile,layout=spec;dst=HERE/'scenes'/(sid+'.npz')
    if dst.exists():return
    sc=open_world(sid,expected_split='test')
    with np.load(BASE/'scenes'/dst.name,allow_pickle=False) as z:
        arch={k:z[k][:,[0,2,2],...].copy() for k in ('count','single_full','joint','whole')};N=z['N']
        if str(z['profile'])!=profile or str(z['layout'])!=layout or not np.all(N==sc.n_rows):raise ValueError('Cache identity error')
    counts=dict(zip(KEYS,arch.values()));field_counts={k:np.zeros_like(v) for k,v in counts.items()}
    moments=np.zeros((6,3,2,2));field_moments=np.zeros_like(moments)
    gates=np.zeros((6,3),dtype=np.int64);different=np.zeros(6,dtype=np.int64);seen_folds=[];ref_sse=np.zeros((6,6));verified=np.zeros(4)
    with torch.inference_mode():
        for bi,n in enumerate(BUDGETS):
            seen=np.zeros(sc.n_rows,dtype=np.int8)
            for ep in episodes(sc,n,SEED,profile=profile,layout=layout):
                ix=ep.query_rows;pub=ep.context()['inputs'];fieldpub=blinded(pub);ctx=support_context(fieldpub);load=QUAL(pub);seen_folds.append(ep.plan_digest)
                if ctx is not None and load:raise ArithmeticError('Incompatible support eligibility')
                if ctx is not None:
                    allpub=blinded(ep.task(ix)['inputs']);mask,u=proposal(allpub,ctx);guess=np.zeros((len(ix),3));guess[mask]=u
                else:mask=np.zeros(len(ix),dtype=bool);guess=None
                co=HEAD.condition(pub)
                cn=LOAD.condition(pub) if mask.any() else None
                for st in range(0,len(ix),512):
                    inds=ix[st:st+512];take=mask[st:st+len(inds)]
                    inp=ep.task(inds)['inputs'];y=ep.numeric(inds)[1]
                    mean=np.c_[y['total_position_mean_mm'],y['total_orientation_rotvec_deg']]
                    total=HEAD.base_prediction(inp,support_cache=co)['total'].double().numpy()
                    v,ss=total_score(total,mean);moments[bi]+=v[None];ref_sse[bi]+=ss
                    gates[bi]+=[len(inds) if load else 0,take.sum(),len(inds)*(not load)-take.sum()]
                    if take.any():
                        pred=LOAD(inp,support_cache=cn);ot=pred['total'].double().numpy();old=pred['parts'].double().numpy()
                        if not np.array_equal(ot,total):raise ArithmeticError('Previously frozen total changed')
                        truth=np.concatenate((y['source_position_mean_mm'],y['source_orientation_rotvec_deg']),axis=-1)
                        nt,np_=replace_position(ot,old,take,guess[st:st+len(inds)][take])
                        verified=np.maximum(verified,[np.abs(np_[:,:3]-old[:,:3]).max(),np.abs(np_[:,:,3:]-old[:,:,3:]).max(),np.abs(nt[:,3:]-ot[:,3:]).max(),np.abs(np_.sum(1)-nt).max()])
                        if not np.array_equal(np_[~take],old[~take]) or not np.array_equal(nt[~take],ot[~take]):raise ArithmeticError('Fallback rows altered')
                        different[bi]+=np.any(nt[take,:3]!=ot[take,:3],axis=1).sum()
                        a,_=total_score(ot[take],mean[take]);b,_=total_score(nt[take],mean[take]);field_moments[bi]+=np.stack((a,a,b));moments[bi,2]+=b-a
                        for k,a,b in zip(KEYS,source_score(old[take],truth[take]),source_score(np_[take],truth[take])):
                            counts[k][bi,2]+=b-a;field_counts[k][bi]+=np.stack((a,a,b))
                    seen[inds]+=1
            if not np.all(seen==1) or gates[bi].sum()!=sc.n_rows:raise ValueError('Unexpected coverage')
    with np.load(V4/'locked_test/scenes'/dst.name,allow_pickle=False) as prev:
        if str(prev['scene'])!=sid or str(prev['profile'])!=profile or str(prev['layout'])!=layout:raise ArithmeticError('Wrong historical total')
        if not np.allclose(ref_sse,prev['total'],rtol=1e-8,atol=1e-7):raise ArithmeticError('Rowwise frozen total SSE mismatch')
    if np.max(verified[:3])!=0 or verified[3]>5e-5 or not np.array_equal(counts['single'][:,2,:3],counts['single'][:,1,:3]):raise ArithmeticError('Unexpected non-field changes')
    if not np.array_equal(counts['single'][:,2,:,3:],counts['single'][:,1,:,3:]):raise ArithmeticError('Should preserve angular sources')
    if not np.array_equal(moments[:,0],moments[:,1]):raise ArithmeticError('v6 changed old total')
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp,N=N,gates=gates,different=different,moments=moments,field_moments=field_moments,
       folds=seen_folds,verified=verified,model=sc.model,profile=profile,layout=layout,old_cache_sha256=sha(BASE/'scenes'/dst.name),
       **counts,**{'field_'+k:v for k,v in field_counts.items()})
    tmp.replace(dst)
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=38);args=p.parse_args()
    specs=schedule('test');assert len(specs)==427
    cert=json.loads((TYPE/'calibration/protocol.json').read_bytes());lock=json.loads((BASE/'lock.json').read_bytes())
    pins={'generic_gate.py':'93261e6c803da6c2fd5c12dddf12a55ad87474a6439cf47156cd6de6c3751f8b','gp.py':'4c31b5138f1e6ce938b2b5b489725952dbe939d83b9edba1acb7ab31d5b33541','continuous_priors.json':'051b0414bba3eaa7cb1cfb24752b5ea72e9973a9e5c8717a8e4cfe54dc122363'}
    if any(sha(TYPE/k)!=v for k,v in pins.items()):raise ValueError('Unfrozen field')
    if sha(V6/'best.pt')!='6bdeec1868e8710ba083f18b0f9c264b515caf4452448f8415fde18cef5aea0c':raise ValueError('Different mechanical release')
    paths=[HERE/'protocol.json',Path(__file__),BASE/'lock.json',BASE/'results.json',V6/'best.pt',V4/'best.pt',V4/'locked_test/protocol.json',TYPE/'calibration/protocol.json',TYPE/'design.json',TYPE.parent/'predict_field.py',TYPE.parent.parent/'sentinel/mechanics.py']
    doc={'field_sha':pins,'provenance':{str(p.relative_to(ROOT)):sha(p) for p in paths},'test_split_sha':hashlib.sha256(json.dumps(specs).encode()).hexdigest(),
         'cache_fingerprints':{sid:sha(BASE/'scenes'/(sid+'.npz')) for _,sid,*_ in specs},'cases':427,'seed':SEED,'notes':'this implementation and protocol are fixed prior to the first combined test. No model selection.'}
    cfg=HERE/'lock.json'
    if cfg.exists() and json.loads(cfg.read_bytes())!=doc:raise RuntimeError('Test lock differs')
    put(cfg,doc)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,mp_context=mp.get_context('fork')) as pool:
        for i,_ in enumerate(pool.map(one,specs),1):
            if i%50==0:print(i,flush=True)
    put(HERE/'coverage_complete.json',{'installations':427,'lock':sha(cfg)})
if __name__=='__main__':main()
