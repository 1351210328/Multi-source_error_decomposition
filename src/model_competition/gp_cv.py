"""Structure-held Train GP comparison with identical support prefixes, queries and random draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import chi2, norm

from src.models.ger_probability.geometry import amplitude, describe, effective_span
from src.models.ger_v0.data import BUDGETS, ROOT, Production, json_read, digest
from src.models.ger_v0.public import Robot
from src.models.ger_v0.probability import matern32
from src.models.ger_v0.train import revision
from .gp_structure_fit import fit
from .panels import partition
from .training import record

PAIRS = [("K0","A0"),("K1","A0"),("K2","A0"),("K0","A1"),("K0","A2"),("K0","A3"),
         ("K1","A1"),("K1","A2"),("K1","A3"),("K2","A1"),("K2","A2"),("K2","A3"),("K3","A0")]
METRICS = ["joint_nll","es","vs","cov_t","cov_r","coverage50","coverage80","coverage95",
           "joint50","joint80","joint95","width_t","width_r","p90_width_t","p90_width_r",
           "cross_t","cross_r","reduction","mean_rmse_t","mean_rmse_r"]


def extract(root, dest, *, canonical=False):
    dataset = Production(root)
    rows = partition(dataset.records("Train"),-1)[0]
    rng = np.random.default_rng(731)
    structures = {i["signature"]:i["structure"] for i in json_read(ROOT/"configs/split_manifest_v531.json")["models"]}
    data = {}
    for i,row in enumerate(rows):
        grid = dataset.grid(row)
        _, field = dataset.train_labels(row)
        ids = rng.choice(400,64,replace=False)
        xyz = grid.nominal[:,0,:3,3]
        features,extent,_ = describe(grid.q,xyz)
        robot = Robot.from_public(grid.robot)
        with np.load(dataset._path(row,"episodes.npz"),allow_pickle=False) as f:
            support = np.stack([f[f"fold{n}_R1_support"][:512,0] for n in range(2)])
            query_ids=np.full((2,400),-1,dtype=int)
            blocks = []
            for n in range(2):
                pool = np.unique(f[f"fold{n}_R1_query"][:,0])
                query_ids[n,:len(pool)]=pool
                gen = np.random.default_rng([731,i,n])
                anchor = gen.choice(pool)
                near = pool[np.argsort(np.linalg.norm((grid.q[pool]-grid.q[anchor])/extent,axis=1))[:8]]
                blocks.append([near,gen.choice(pool,8,replace=False)])
        items=dict(q=grid.q[ids],r=field[ids],all_q=grid.q,xyz=xyz,all_r=field,
                   features=features,extent=extent,limits=np.ptp(robot.limits,axis=1),
                   queries=query_ids,length=robot.features[174:181].sum(),support=support,blocks=np.array(blocks))
        if canonical:
            from src.models.ger_probability.geometry import size_features
            values = []
            for view in ("full","no_load","no_orientation","no_physical","native"):
                features = size_features(Robot.from_public(grid.robot_view(view)))
                values.append([np.nan,np.nan] if features is None else features)
            items["canonical"] = np.asarray(values)
        if i==0:
            for k,v in items.items():
                v=np.asarray(v)
                data[k]=np.lib.format.open_memmap(dest/(k+".npy"),mode="w+",dtype=v.dtype,
                                                 shape=(len(rows),*v.shape))
        for k,v in items.items():
            data[k][i]=v
    for v in data.values():
        v.flush()
    record(dest/"catalog.json",dict(ids=[r.directory for r in rows],models=[r.model for r in rows],
           structures=[structures[r.signature] for r in rows],commit=revision(),fingerprint=dataset.fingerprint))


def load_data(folder):
    return {p.stem:np.load(p,mmap_mode="r") for p in folder.glob("*.npy")}


def predictive_scores(err,cov,sd,units,draws):
    # Model covariance of the standardized 8x6 block is separable.
    k=len(err)
    root=np.linalg.cholesky(cov)
    white=solve_triangular(root,err/sd,lower=True)
    nll=(np.mean(white**2)+np.log(2*np.pi))/2 + np.log(sd/units).mean()+np.log(root.diagonal()).mean()
    sigma=np.sqrt(cov.diagonal())[:,None]*sd
    z=err/sigma
    dz=(root@draws)*(sd/units)
    target=err/units
    norm6=lambda m:np.sqrt(np.mean(m*m,axis=(-2,-1)))
    es=norm6(dz-target).mean()-.5*norm6(dz[:8]-dz[8:]).mean()
    left,right=np.triu_indices(k,1)
    vs=np.mean((np.abs(target[left]-target[right])**.5-
                np.mean(np.abs(dz[:,left]-dz[:,right])**.5,axis=0))**2)
    marg=(err**2-sigma**2).reshape(k,2,3).mean((0,2))
    off=(err[left]*err[right]-cov[left,right,None]*sd**2).reshape(-1,2,3).mean((0,2))
    width=(2*MARG[-1]*sigma).reshape(k,2,3)
    return [nll,es,vs,*marg,*[(np.abs(z)<=t).mean() for t in MARG],
            *[(np.sum(z*z,axis=1)<=t).mean() for t in JOINT],*width.mean((0,2)),
            *(np.sort(width[:,:,0],axis=0)[-2]*.7+np.sort(width[:,:,0],axis=0)[-1]*.3),*off,1-cov.diagonal().mean(),
            *np.sqrt(np.mean(err.reshape(k,2,3)**2,axis=(0,2)))]


MARG=norm.ppf([.75,.9,.975])
JOINT=chi2.ppf([.5,.8,.95],6)


def score_one(i):
    q,xyz,r = (DATA[k][i] for k in ("all_q","xyz","all_r"))
    out=np.zeros((2,len(PAIRS),13,2,len(METRICS)))
    for side,support in enumerate(DATA["support"][i]):
        ordered,first=np.unique(support,return_index=True)
        order=np.argsort(first)
        pool=ordered[order]
        counts=np.searchsorted(first[order],BUDGETS)

        # Include the actual query half only; unselected support-side sites are not visible.
        full_query=DATA["queries"][i,side]
        full_query=full_query[full_query>=0]
        for block,queries in enumerate(DATA["blocks"][i,side]):
            draws=np.random.default_rng([731,i,side,block]).normal(size=(16,len(queries),6))
            for vis,branch in enumerate(("visible","hidden")):
                laws=LAWS[branch]
                for kind, law in laws.items():
                    for b,n in enumerate(counts):
                        observed=np.union1d(pool[:n],full_query)
                        feat,ext,c=describe(q[observed],xyz[observed])
                        span=(DATA["limits"][i] if vis==0 or kind=="K3" else
                              effective_span(ext,c,np.array(law["span_prior"])) if law["effective_span"]
                              else np.array(law["joint"]))
                        x=q/(span*np.array(law["length"]))
                        spread=(law["span_uncertainty"]*np.sqrt(8/(8+c))
                                if vis and kind not in ("K0","K3") else 0.)
                        def kernel(a,d):
                            dist=cdist(x[a],x[d])
                            if spread:
                                return .5*(matern32(dist,np.exp(spread))+matern32(dist,np.exp(-spread)))
                            return matern32(dist,1.)
                        s=pool[:n]
                        gram=kernel(s,s)
                        gram.flat[::n+1]+=1e-9
                        chol=np.linalg.cholesky(gram)
                        w=solve_triangular(chol,kernel(s,queries),lower=True)
                        mu=w.T@solve_triangular(chol,r[s,0],lower=True)
                        prior=kernel(queries,queries)
                        for j,(candidate,a) in enumerate(PAIRS):
                            if candidate!=kind:
                                continue
                            sd=amplitude(law["amplitudes"][a],feat)
                            for task,rho in enumerate((1.,.3)):
                                cov=prior-rho**2*(w.T@w)
                                out[vis,j,b,task]+=np.array(predictive_scores(
                                    r[queries,task]-rho*mu,cov,sd,UNITS,draws))*.25
    return i,out


def fit_task(job):
    branch,fold,ids=job
    result=fit(DATA,ids,branch,("K0","K1","K2","K3"),ORACLE)
    return branch,fold,result


def main(args):
    global DATA,LAWS,ORACLE,UNITS
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    extract(args.dataset,dest)
    DATA=load_data(dest)
    catalog=json_read(dest/"catalog.json")
    clusters=np.array(catalog["structures"])
    unique=np.unique(clusters)
    rng=np.random.default_rng(731)
    groups=np.array_split(rng.permutation(unique),3)
    folds=[np.flatnonzero(np.isin(clusters,g)) for g in groups]
    # Oracle used only in this comparison executable.
    ORACLE=json_read(ROOT/"configs/generation_parameter_protocol.repeat_shared.production.json")["R"]["length"]
    ctx=mp.get_context("fork")
    jobs=[(b,n,np.setdiff1d(np.arange(len(clusters)),held)) for n,held in enumerate(folds)
          for b in ("visible","hidden")]
    laws=[{} for _ in folds]
    with ProcessPoolExecutor(3,mp_context=ctx) as pool:
        for branch,n,result in pool.map(fit_task,jobs):
            laws[n][branch]=result
            record(dest/f"fold{n}_{branch}.json",result)
            print("fit",n,branch,flush=True)
    scores=np.lib.format.open_memmap(dest/"scores.npy",mode="w+",dtype="float64",
                                   shape=(len(clusters),2,len(PAIRS),13,2,len(METRICS)))
    for n,held in enumerate(folds):
        LAWS=laws[n]
        ref=LAWS["visible"]["K0"]["amplitudes"]["A0"]
        UNITS=amplitude(ref,ref["mean"])
        with ProcessPoolExecutor(args.workers,mp_context=ctx) as pool:
            for j,(i,score) in enumerate(pool.map(score_one,held,chunksize=3)):
                scores[i]=score
                if j%300==0:print("scored",n,j,flush=True)
        scores.flush()
    record(dest/"closed.json",dict(folds=[g.tolist() for g in groups],metrics=METRICS,
           candidates=PAIRS,commit=revision(),scores_sha256=digest(dest/"scores.npy")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=20)
    main(parser.parse_args())
