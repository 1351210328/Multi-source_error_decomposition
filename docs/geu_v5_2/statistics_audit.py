"""Empirical covariance, approximation costs and G/E response overlap."""
import argparse
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky
from scipy.stats import qmc

ROOT=Path(__file__).resolve().parent
V5=ROOT.parent/"geu_v5"
OLD=ROOT.parent/"geu_v5_1"
sys.path[:0]=[str(V5),str(OLD)]
from geu_v5.fields import subspace
from geu_v5.installation import MODES, SCALES, FIXTURES, setup, sobol
from identifiability import system
from random_field import Field, coordinates, embedding, kernel_matrix, sample, seed
from representatives import load_representatives

DRAWS=16000
LIMITS={"correlation_max_error":.07,"repeat_cross_max":.06,"mean_sd_max":.06,
        "near_far_min_difference":.30}


def factor_covariance(x):
    x=x.reshape(len(x),-1)
    return np.cov(x,rowvar=False)


def empirical(bounds,spec,sig,root_seed):
    q0=np.full(6,.35)
    u=np.array([q0,q0+[.03,0,0,0,0,0],q0+[.06,0,0,0,0,0],
                q0+[.20,0,0,0,0,0],q0+.55,q0+.62])
    q=bounds[:,0]+u*(bounds[:,1]-bounds[:,0])
    norm=coordinates(q,bounds,MODES)
    cov=np.asarray(spec.covariance)
    sd=np.sqrt(np.diag(cov))
    spatial=kernel_matrix(norm,MODES,spec)
    target=np.kron(spatial,cov/np.outer(sd,sd))
    r=sample(q,bounds,MODES,spec,global_seed=root_seed,representative=sig,slot=0,sweeps=DRAWS)
    scaled=(r/sd).transpose(1,0,2)
    empirical=factor_covariance(scaled)
    auto=np.stack([empirical[::6,::6],empirical[1::6,1::6],empirical[2::6,2::6],
                   empirical[3::6,3::6],empirical[4::6,4::6],empirical[5::6,5::6]]).mean(axis=0)
    independent=scaled.reshape(DRAWS//2,2,-1)
    cross=np.cov(independent[:,0].T,independent[:,1].T)[:36,36:]
    scores=dict(max_joint_output_covariance_error=float(np.max(abs(empirical-target))),
                max_repeat_cross_covariance=float(np.max(abs(cross))),
                largest_absolute_mean_in_sd=float(np.max(abs(scaled.mean(axis=0)))),
                near_empirical=float(auto[0,1]),far_empirical=float(auto[0,4]),
                near_target=float(spatial[0,1]),far_target=float(spatial[0,4]),
                marginal_output_covariance_empirical=factor_covariance(r[0]).tolist(),
                marginal_output_covariance_target=cov.tolist(),
                point_correlation=auto.tolist(),kernel=spatial.tolist(),
                normalized=norm.tolist())
    assert scores["max_joint_output_covariance_error"]<LIMITS["correlation_max_error"]
    assert scores["max_repeat_cross_covariance"]<LIMITS["repeat_cross_max"]
    assert scores["largest_absolute_mean_in_sd"]<LIMITS["mean_sd_max"]
    assert scores["near_empirical"]-scores["far_empirical"]>LIMITS["near_far_min_difference"]
    return scores


def approximations(spec, grid):
    start=perf_counter()
    k=kernel_matrix(grid,MODES,spec)
    kernel_ms=(perf_counter()-start)*1000
    n=len(k)
    answers=[]
    start=perf_counter()
    exact=cholesky(k,lower=True)
    answers.append(dict(method="exact Cholesky",rank=n,ms=(perf_counter()-start)*1000,
                        max_abs=float(np.max(abs(exact@exact.T-k))),rel_fro=0.))
    for rank in (64,128,256):
        start=perf_counter()
        low=np.zeros((n,rank))
        var=np.diag(k).copy()
        for i in range(rank):
            a=np.argmax(var)
            low[:,i]=(k[:,a]-low[:,:i]@low[a,:i])/np.sqrt(var[a])
            var-=low[:,i]**2
        ms=(perf_counter()-start)*1000
        err=low@low.T-k
        answers.append(dict(method="pivoted Cholesky",rank=rank,ms=ms,
                            max_abs=float(np.max(abs(err))),rel_fro=float(np.linalg.norm(err)/np.linalg.norm(k))))
    x=embedding(grid,MODES,spec.length)
    for rank in (128,256,512):
        start=perf_counter()
        rng=np.random.default_rng(812)
        w=rng.standard_normal((x.shape[1],rank//2))/np.sqrt(rng.chisquare(3,rank//2)/3)
        phase=x@w
        f=np.concatenate((np.cos(phase),np.sin(phase)),axis=1)*np.sqrt(2/rank)
        ms=(perf_counter()-start)*1000
        err=f@f.T-k
        answers.append(dict(method="paired Fourier (Matérn 3/2 spectrum)",rank=rank,ms=ms,
                            max_abs=float(np.max(abs(err))),rel_fro=float(np.linalg.norm(err)/np.linalg.norm(k))))
    return dict(kernel_ms=kernel_ms,benchmarks=answers)


def overlap(model,stage,bounds,spec):
    u=sobol(7,.12,9103)
    q=bounds[:,0]+(u+1)/2*(bounds[:,1]-bounds[:,0])
    spatial=kernel_matrix(coordinates(q,bounds,MODES),MODES,spec)
    cov=np.asarray(spec.covariance)/np.outer(SCALES,SCALES)
    ge,g,*_=system(model,stage,u)
    n,l,c,_=ge.shape
    draws=sample(q,bounds,MODES,spec,global_seed=103157,representative=model["path"],slot=199,sweeps=256)
    draws=(draws/SCALES).transpose(0,2,1)
    report={}
    for name,j in (("G",np.broadcast_to(g[:,None],(n,l,c,30))),
                   ("E",ge[...,30:]),("GE",ge)):
        axes,s,_,condition=subspace(j.reshape(n*l*c,-1))
        averaged=axes.reshape(n,l,c,-1).sum(axis=1)
        projected=np.einsum("qdk,qdr->kr",averaged,draws)
        expectation=np.einsum("qdk,qp,de,pek->",averaged,spatial,cov,averaged,optimize=True)
        denom=l*n*np.trace(cov)
        empirical=np.sum(projected*projected,axis=0)/(l*np.sum(draws**2,axis=(0,1)))
        report[name]=dict(rank=len(s),condition=condition,expected_projected_energy_fraction=expectation/denom,
                          empirical_p10_p50_p90=np.quantile(empirical,[.10,.50,.90]).tolist())
    return report


def main(output,bounded):
    fixture=json.loads((ROOT/"r_fixture.json").read_text())
    spec=Field(fixture["kernel"],tuple(fixture["length"]),tuple(map(tuple,fixture["covariance"])))
    entries=load_representatives(V5/"split_manifest.json",V5/"evidence/usd_snapshot.json.gz")
    stages={x["path"]:x for x in map(json.loads,(OLD/"stage_mass.jsonl").read_text().splitlines())}
    data=dict(draws_per_robot=DRAWS,thresholds=LIMITS, grade="D", robots={})
    seed_keys=set()
    for name in FIXTURES:
        (group,model),=[entry for entry in entries if entry[1]["label"]==name]
        stage=stages[group["path"]]
        _,bounds,*_=setup(model,stage)
        seed_keys.update(seed(fixture["seed"],group["signature"],0,k) for k in range(DRAWS))
        result=empirical(bounds,spec,group["signature"],fixture["seed"])
        result["response_overlap"]=overlap(model,stage,bounds,spec)
        data["robots"][name]=result
        print(name,result["near_empirical"],result["far_empirical"],result["max_joint_output_covariance_error"],flush=True)
    all_k=[x["kernel"] for x in data["robots"].values()]
    data["cross_robot_kernel_max_abs"]=float(max(np.max(abs(np.asarray(a)-all_k[0])) for a in all_k))
    assert data["cross_robot_kernel_max_abs"]<1e-14
    data["distinct_robot_probe_seeds"]=len(seed_keys)
    assert len(seed_keys)==len(FIXTURES)*DRAWS
    # Representative 400-point nominal fixture grid. This benchmark excludes physical solvers.
    grid=qmc.Sobol(6,scramble=True,seed=201).random_base2(9)[:400]
    data["performance"]=approximations(spec,grid)
    summary=json.loads(gzip.decompress(bounded.read_bytes()))
    data["batch_observations"]=summary["observations"]
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("bounded",type=Path)
    a=p.parse_args()
    main(a.output,a.bounded)

