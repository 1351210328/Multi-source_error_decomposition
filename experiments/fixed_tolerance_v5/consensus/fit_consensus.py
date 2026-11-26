"""Fit conditional conservative directions on all training parents; stop before any development access."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.data.world_data import scene_ids

def groups(c):
    return ((c[:,0]>.15).astype("u1")+2*(c[:,1]>=.5)+4*(c[:,4:6].min(1)>=.999)
            +8*(c[:,6]>=.999)+16*(c[:,7:10].min(1)>=.999)).astype("u1")

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,data):
    p.with_suffix(".tmp").write_text(json.dumps(data,indent=2,allow_nan=False));p.with_suffix(".tmp").replace(p)

def bind():
    fn=ctypes.CDLL(str(HERE/"interval.so")).fit_dimension
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*7+[ctypes.c_int]
    fn.restype=None
    return fn

def fit_one(fn,d,d4,bank,g,err,tau,w,threads):
    scores=np.zeros((32,2),dtype="i8")
    fn(d,len(g),*[a.ctypes.data for a in [d4,bank,g,err,tau,w,scores]],threads)
    return scores

def test_kernel():
    rng=np.random.default_rng(51519);n=60
    z=rng.normal(0,.2,(n,4,6)).astype("f");bank=rng.normal(0,.2,(n,3,6,6)).astype("f")
    group=np.zeros(n,dtype="u1");tau=np.array([.22,.08])
    e=rng.normal(0,.15,(n,4,6));w=np.zeros((32,2,13),dtype="f");w[:,:,0]=1;fn=bind()
    for d,src,col in [(0,-1,-1),(1,0,1),(7,2,3)]:
        old=e.copy();u=w.copy()
        scores=fit_one(fn,d,z,bank,group,e,tau,w,1)
        direction=np.zeros_like(old)
        if d==0:direction=z.copy()
        else:direction[:,src]=bank[:,src,:,col];direction[:,3]=-bank[:,src,:,col]
        for k in (0,1):
            sl=slice(3*k,3*k+3);previous=u[0,k,d];values=range(0,81) if d==0 else range(-64,65)
            results={}
            for p in values:
                h=(abs(old[:,:,sl]+(p/64-previous)*direction[:,:,sl].astype("d"))<=tau[k]).all(1)
                results[p]=int(h.sum()+3*h.all(1).sum())
            best=min(values,key=lambda p:(-results[p],abs(p-previous*64),abs(p),p))
            assert int(w[0,k,d]*64)==best and scores[0,k]==results[best]
            assert np.max(np.abs(e[:,:,sl]-(old[:,:,sl]+(best/64-previous)*direction[:,:,sl].astype("d"))))<1e-12
    print("Exact interval sweep agrees with exhaustive candidate enumeration",flush=True)

def main():
    if Path(sys.executable).parent.parent.name!="genshin":raise RuntimeError("Use genshin")
    test_kernel()
    cache=HERE.parent/"model";receipt=cache/"features_complete.json"
    lock=HERE.parent/"threshold/locked_thresholds.json"
    if digest(receipt)!="552a40d88bcd73c126b63a4333b0ccfb065d1e3fd3d1e4434ca9cee2ed7f9dfe" or digest(lock)!="54c4ed38fa1955ea5046f060ab1477094ee018d4c128423c7af996a1be93776b":raise ValueError("Cohort or threshold differs")
    limits=json.loads(lock.read_bytes());tau=np.array([limits["position_threshold_mm"],limits["orientation_threshold_deg"]])
    paths=sorted((cache/"cache/train").glob("phys_*.npz"))
    ids=set();n=6024995
    err=np.empty((n,4,6),dtype="d");z=np.empty((n,4,6),dtype="f");bank=np.empty((n,3,6,6),dtype="f");g=np.empty(n,dtype="u1");i=0
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            sid=str(data["scene"]);nrow=len(data["row"]);s=slice(i,i+nrow)
            if sid in ids or not np.array_equal(np.sort(data["row"]),np.arange(nrow)):raise ValueError("Duplicate installation or missing row")
            ids.add(sid);z[s]=data["delta4"];err[s]=data["err"];err[s]+=z[s];bank[s]=data["bank"];g[s]=groups(data["ctx"]);i+=nrow
    if i!=n or ids!=set(scene_ids("train")):raise ValueError("Training must cover the entire group")
    print("Loaded",len(ids),i,"train rows",flush=True)
    fn=bind();w=np.zeros((32,2,13),dtype="f");w[:,:,0]=1
    trace=[];previous=np.zeros(2,dtype="i8")
    for epoch,order in enumerate((range(13),reversed(range(13))),1):
        for d in order:
            t=time.monotonic();s=fit_one(fn,d,z,bank,g,err,tau,w,20);actual=s.sum(0)
            if np.any(actual<previous):raise ArithmeticError(("Training objective fell",epoch,d,actual,previous))
            previous=actual.copy();trace.append(dict(sweep=epoch,direction=d,train_score=actual.tolist(),seconds=time.monotonic()-t))
            print(epoch,d,actual.tolist(),round(time.monotonic()-t,3),flush=True)
        np.save(HERE/f"weights_{epoch}.npy",w)
    write(HERE/"training_receipt.json",dict(cases=len(ids),rows=n,features_sha256=digest(receipt),threshold_sha256=digest(lock),
        group_counts=np.bincount(g,minlength=32).tolist(),trace=trace,programs={k:digest(HERE/k) for k in ("protocol.json","kernel.cpp","fit_consensus.py","code/model.py")},
        weights={str(e):digest(HERE/f"weights_{e}.npy") for e in (1,2)}))

if __name__=="__main__":main()

