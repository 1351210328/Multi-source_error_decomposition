"""Paired unchanged-input evaluation of the frozen payload gate on the full held-aside calibration cohort."""
from pathlib import Path
import argparse, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import BUDGETS,episodes,open_world,scene_ids
from inference.predict import load_model_class

V5=ROOT/'experiments/fixed_tolerance_v5/model/constrained'
CACHE=ROOT/'experiments/fixed_tolerance_v5/bounds/calibration_candidate'
LOCK=HERE.parent/'evaluation/lock.json'
SEED=325483
CHUNK=384
NFIELD=65

def dh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
    f=p.with_name(p.name+f'.{os.getpid()}.tmp');f.write_text(json.dumps(v,allow_nan=False,indent=2));f.replace(p)
def load_model(p,code):
    ck=torch.load(p,map_location='cpu',weights_only=True);m=load_model_class(code)(**ck['model_kwargs'])
    m.load_state_dict(ck['state_dict'],strict=True);return m.eval()

def initialize(reg):
    global A,B,gate,lim,cached
    torch.set_num_threads(1);A=load_model(V5/'best.pt',V5/'code')
    ck=Path(reg["checkpoint"]);B=load_model(ck,Path(reg["code_dir"]))
    gate=B.forward.__globals__["qualifies"]
    aa=A.state_dict();bb=B.state_dict()
    if not all(k in bb and torch.equal(v,bb[k]) for k,v in aa.items()):raise ValueError('Off-gate parent weights changed')
    lim=np.array([reg["position_mm"]]*3+[reg["orientation_deg"]]*3)
    cached=json.loads((CACHE/'complete.json').read_bytes())['files']

def metrics(err):
    ok=err<=lim;whole=ok.all(1)
    return np.r_[ok.sum(0).ravel(),ok.reshape(-1,4,2,3).all(3).sum(0).ravel(),whole.sum(0),
                 whole.reshape(-1,2,3).all(2).sum(0),whole.all(1).sum(),np.square(err).sum(0).ravel()]

def run(spec):
    sid,profile,layout,replay=spec
    to=HERE/'scenes'/(sid+'.npz')
    if to.exists():return
    p=CACHE/'scenes'/(sid+'.npz')
    if dh(p)!=cached[sid]:raise ValueError('Parent cache fingerprint changed')
    sc=open_world(sid,expected_split='calibration')
    with np.load(p,allow_pickle=False) as data:
        base=data['source_abs'];t_err=data['residual'];folds=data['fold_digests'].tolist()
        assert str(data['scene'])==sid and str(data['profile'])==profile and str(data['layout'])==layout and np.array_equal(data['budgets'],BUDGETS)
    assert base.shape==(6,sc.n_rows,4,6) and t_err.shape==(6,sc.n_rows,6)
    m=np.zeros((6,2,2,NFIELD));n=np.zeros((6,2),dtype=np.int64)
    calls=np.zeros(2,dtype=np.int64);efolds=np.zeros((6,2),dtype=np.int8);squares=np.square(t_err).sum(1);gap=0.
    with torch.inference_mode():
        for b,budget in enumerate(BUDGETS):
            seen=np.zeros(sc.n_rows,dtype=np.uint8)
            for j,ep in enumerate(episodes(sc,budget,SEED,profile=profile,layout=layout)):
                if ep.plan_digest!=folds[b*2+j]:raise ValueError('Fold differs from saved parent')
                ctx=ep.context()['inputs'];q=int(gate(ctx));ix=ep.query_rows
                efolds[b,j]=q;seen[ix]+=1;n[b,q]+=len(ix)
                parent=metrics(base[b,ix]);m[b,q,0]+=parent
                if not q:m[b,q,1]+=parent
                if not(q or replay):continue
                ca=A.condition(ctx);cb=B.condition(ctx)
                for start in (range(0,len(ix),CHUNK) if q else (0,)):
                    ids=ix[start:start+CHUNK];public=ep.task(ids)['inputs'];yy=ep.numeric(ids)[1]
                    assert bool(q)==bool(gate(public))
                    a=A(public,support_cache=ca);bb=B(public,support_cache=cb)
                    tar=np.concatenate((yy['source_position_mean_mm'],yy['source_orientation_rotvec_deg']),axis=-1)
                    ty=np.c_[yy['total_position_mean_mm'],yy['total_orientation_rotvec_deg']]
                    native_total=a['total'].double().numpy()
                    native_base=np.abs(a['parts'].double().numpy()-tar)
                    if not torch.equal(a['total'],bb['total']):raise ValueError('Different total prediction')
                    if not np.array_equal(native_base,base[b,ids]) or not np.array_equal(native_total-ty,t_err[b,ids]):raise ValueError('Archived parent mismatch')
                    c=bb['parts'].double().numpy();gap=max(gap,float(np.abs(c.sum(1)-native_total).max()));calls[q]+=len(ids)
                    if q:m[b,1,1]+=metrics(np.abs(c-tar))
                    elif not torch.equal(a['parts'],bb['parts']):raise ValueError('Ungated path differs from incumbent')
            if not np.all(seen==1):raise ValueError('Query duplication')
    assert gap<3e-5 and np.isfinite(m).all()
    temp=to.with_name(sid+'.tmp.npz');np.savez_compressed(temp,metric=m,counts=n,total_squares=squares,calls=calls,closure=gap,fold_eligibility=efolds,robot=sc.model,profile=profile,layout=layout);os.replace(temp,to)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=26);a=ap.parse_args()
    if Path(sys.executable).parent.parent.name!='genshin':raise ValueError('Use genshin')
    reg=json.loads(LOCK.read_bytes());p0=CACHE/'protocol.json';old=json.loads(p0.read_bytes())
    for f,h in reg['checksums'].items():
        if dh(Path(f))!=h:raise ValueError('Frozen input changed: '+str(f))
    if old['seed']!=SEED or dh(V5/'best.pt')!=old['checkpoint_sha256']:raise ValueError('Different old model')
    cd=Path(reg['code_dir']);same={}
    for p in (V5/'code').glob('*.py'):
        name='incumbent_v5.py' if p.name=='model.py' else p.name
        if dh(p)!=dh(cd/name):raise ValueError('Off-gate shared source differs')
        same[p.name]=dh(p)
    rows=old['scene_ids_and_profile_layout'];assert len(rows)==427 and {x[0] for x in rows}==set(scene_ids('calibration'))
    ex=set();samples=[];spec=[]
    for sid,pr,la in rows:
        check=(pr,la) not in ex;ex.add((pr,la));spec.append([sid,pr,la,check])
        if check:samples.append(sid)
    protocol=dict(rule='V6 locked world gate versus v5 constrained_no_install_shift; all 427 calibration installations, each physical row once at all six budgets; inherited public masks and query folds. Gate predicate from selected release. No retraining or selection.',gate_definition='all four mechanical fields complete and each public load mass hidden',sha_v6=dh(Path(reg['checkpoint'])),sha_v5=dh(V5/'best.pt'),lock_sha=dh(LOCK),seed=SEED,budgets=BUDGETS,threshold=[reg['position_mm'],reg['orientation_deg']],source_program=dh(Path(__file__)),historical_protocol=dh(p0),historical_cache=dh(CACHE/'complete.json'),ancestor_files=same,offgate_direct_replay='first registered calibration instance per profile/layout; one entire chunk for every nonqualifying fold',samples=samples,specs=spec,bootstrap='5000 installation-cluster paired row-weighted percentile draws seed 683299, identical draws per arm and across all six budgets.')
    pp=HERE/'protocol.json';protocol=json.loads(json.dumps(protocol))
    if pp.exists() and json.loads(pp.read_bytes())!=protocol:raise ValueError('Protocol changed')
    put(pp,protocol);(HERE/'scenes').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,initargs=(reg,)) as pool:
        for k,_ in enumerate(pool.map(run,spec),1):
            if k%100==0:print(k,flush=True)
    print('All 427 score records complete',flush=True)
if __name__=='__main__':main()

