"""Fixed-K1, structure-held Train audit of canonical and population amplitude laws."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from src.models.ger_probability.geometry import amplitude, describe, effective_span
from src.models.ger_v0.data import BUDGETS, ROOT, digest, json_read
from src.models.ger_v0.probability import matern32
from src.models.ger_v0.train import revision
from .gp_cv import extract, load_data, METRICS, PAIRS, predictive_scores
from .gp_structure_fit import refit_amplitude, energies, whiten
from .training import record


VIEWS = ("full","no_load","no_orientation","no_physical","native")
CANDIDATES = ("original_A2","canonical_A2","population")
EXTRA = ("sigma_mae_t_mm","sigma_mae_r_rad")
REFERENCE = ROOT / "reports/deep_learning_pretraining_readiness/final/GP_MODEL_COMPARISON.json"


def evaluate(i):
    q, xyz, r = (DATA[k][i] for k in ("all_q","xyz","all_r"))
    out = np.zeros((2,3,13,2,len(METRICS)+2))
    out[:,0,:,:,:-2] = OLD[i,:,PAIRS.index(("K1","A2"))]
    for side, support in enumerate(DATA["support"][i]):
        unique, first = np.unique(support,return_index=True)
        order = np.argsort(first)
        pool, counts = unique[order], np.searchsorted(first[order],BUDGETS)
        query = DATA["queries"][i,side]
        query = query[query>=0]
        blocks = DATA["blocks"][i,side]
        idx = blocks.reshape(-1)
        draws = [np.random.default_rng([731,i,side,j]).normal(size=(16,len(block),6))
                 for j,block in enumerate(blocks)]
        for b,n in enumerate(counts):
            support_ids = pool[:n]
            public = np.union1d(support_ids,query)
            old_feature = describe(q[public],xyz[public])[0]
            for v,branch in enumerate(("visible","hidden")):
                law,rule,pop = LAWS[branch]
                original = amplitude(law["amplitudes"]["A2"],old_feature)
                f = DATA["canonical"][i,0 if v==0 else 3]
                sd = amplitude(rule,f) if np.isfinite(f).all() else pop
                target = TARGET[i,v]
                for c,scale in enumerate((original,sd,pop)):
                    out[v,c,b,:,-2:] += .5*np.abs(scale[::3]-target)
                span = (DATA["limits"][i] if v==0 else
                        effective_span(np.ptp(q[support_ids],axis=0),n,np.array(law["span_prior"])))
                spread = law["span_uncertainty"]*np.sqrt(8/(8+n)) if v else 0.
                x = q/(span*np.array(law["length"]))
                def kernel(left,right):
                    d=cdist(x[left],x[right])
                    if spread:
                        return .5*(matern32(d,np.exp(spread))+matern32(d,np.exp(-spread)))
                    return matern32(d,1.)
                gram=kernel(support_ids,support_ids)
                gram.flat[::n+1]+=1e-9
                chol=np.linalg.cholesky(gram)
                w=solve_triangular(chol,kernel(support_ids,idx),lower=True)
                mu=w.T@solve_triangular(chol,r[support_ids,0],lower=True)
                for j,block in enumerate(blocks):
                    sl=slice(j*len(block),(j+1)*len(block))
                    prior=kernel(block,block)
                    reduction=w[:,sl].T@w[:,sl]
                    for t,rho in enumerate((1.,.3)):
                        err=r[block,t]-rho*mu[sl]
                        cov=prior-rho**2*reduction
                        corrected=np.asarray(predictive_scores(err,cov,sd,UNITS,draws[j]))
                        baseline=(corrected if np.array_equal(sd,pop) else
                                  predictive_scores(err,cov,pop,UNITS,draws[j]))
                        out[v,1,b,t,:-2]+=.25*corrected
                        out[v,2,b,t,:-2]+=.25*np.asarray(baseline)
    return i,out


def main(dataset, previous, output, workers):
    global DATA, OLD, TARGET, LAWS, UNITS
    output.mkdir(parents=True,exist_ok=False)
    extract(dataset,output,canonical=True)
    DATA=load_data(output)
    ref=json_read(REFERENCE)
    closed=json_read(previous/"closed.json")
    if closed["scores_sha256"]!=ref["score_sha256"] or digest(previous/"scores.npy")!=ref["score_sha256"]:
        raise ValueError("Invalid historical score array")
    catalog=json_read(output/"catalog.json")
    prior_catalog=json_read(previous/"catalog.json")
    for key in ("ids","fingerprint","structures","models"):
        if catalog[key]!=prior_catalog[key]:
            raise ValueError("Historical Train panel drift: "+key)
    for name in DATA.keys()-{"canonical"}:
        if digest(output/(name+".npy"))!=digest(previous/(name+".npy")):
            raise ValueError("Unequal raw panels: "+name)
    OLD=np.load(previous/"scores.npy",mmap_mode="r")
    clusters=np.array(catalog["structures"])
    held_groups=ref["folds"]
    if len(clusters)!=7419 or len(np.unique(clusters))!=46 or sorted(sum(held_groups,[]))!=list(np.unique(clusters)):
        raise ValueError("Invalid held structure inventory")
    desc=DATA["canonical"]
    for view_index in (1,2):
        np.testing.assert_equal(desc[:,0],desc[:,view_index])
    if not np.isnan(desc[:,3:]).all():
        raise ValueError("Unexpected hidden geometry")
    TARGET=np.zeros((len(clusters),2,2))
    scores=np.lib.format.open_memmap(output/"a2_scores.npy",mode="w+",dtype="float64",
        shape=(len(clusters),2,3,13,2,len(METRICS)+2))
    for fold,groups in enumerate(held_groups):
        held=np.flatnonzero(np.isin(clusters,groups))
        fit=np.flatnonzero(~np.isin(clusters,groups))
        LAWS={}
        for v,branch in enumerate(("visible","hidden")):
            law=ref["laws"][fold][branch]["K1"]
            rule,pop,_=refit_amplitude(DATA,fit,branch,law,desc[:,0 if v==0 else 3])
            span=DATA["limits"][held] if v==0 else effective_span(DATA["extent"][held],400,np.array(law["span_prior"]))
            TARGET[held,v]=np.sqrt(energies(DATA["q"][held]/span[:,None,:],whiten(DATA["r"][held]),law["length"]))
            LAWS[branch]=(law,rule,pop)
            record(output/f"fold{fold}_{branch}_amplitude.json",dict(rule=rule,population=pop.tolist(),
                   held_groups=groups,fit=len(fit),held=len(held),length=law["length"]))
        old=ref["laws"][fold]["visible"]["K0"]["amplitudes"]["A0"]
        UNITS=amplitude(old,old["mean"])
        with ProcessPoolExecutor(workers,mp_context=mp.get_context("fork")) as pool:
            for j,(i,values) in enumerate(pool.map(evaluate,held,chunksize=4)):
                scores[i]=values
                if j%400==0: print("held",fold,j,flush=True)
        scores.flush()
    names=METRICS+list(EXTRA)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite held score")
    size=np.searchsorted(ref["size_thresholds_m"],DATA["length"])
    unique=np.unique(clusters)
    profiles=np.array([scores[clusters==g].mean(axis=(0,3)) for g in unique])
    rng=np.random.default_rng(731)
    samples=rng.integers(0,len(unique),(2000,len(unique)))
    comparisons={}
    for v,branch in enumerate(("visible","hidden")):
        for c in (0,2):
            diff=profiles[:,v,1]-profiles[:,v,c]
            point=diff.mean(axis=0)
            ci=np.quantile(diff[samples].mean(axis=1),[.025,.975],axis=0)
            comparisons[branch+"-vs-"+CANDIDATES[c]]={task:{k:[point[t,m],*ci[:,t,m]] for m,k in enumerate(names)}
                                                      for t,task in enumerate("AB")}
    groups=[("size",name,size==j) for j,name in enumerate(("small","medium","large"))]
    groups.append(("overall","all",np.ones(len(size),bool)))
    groups.extend(("structure",g,clusters==g) for g in unique)
    with (output/"A2_SIZE_GENERALIZATION_FINAL.csv").open("x",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["group","stratum","installations","view_equivalence","feature_available","candidate","budget","task",*names])
        for group,label,mask in groups:
            mean=scores[mask].mean(axis=0)
            if group=="structure":
                mean=mean.mean(2,keepdims=True)
            for v,c,b,t in np.ndindex(mean.shape[:-1]):
                writer.writerow([group,label,int(mask.sum()),"|".join(VIEWS[:3] if v==0 else VIEWS[3:]),
                     int(np.isfinite(desc[mask,0 if v==0 else 3]).all(1).sum()),CANDIDATES[c],
                     "macro13" if group=="structure" else BUDGETS[b],"AB"[t],*[format(x,".9g") for x in mean[v,c,b,t]]])
    record(output/"a2_comparison_report.json",dict(commit=revision(),installations=len(size),structures=len(unique),
           views=VIEWS,folds=held_groups,reference_sha256=digest(REFERENCE),scores_sha256=digest(output/"a2_scores.npy"),
           table_sha256=digest(output/"A2_SIZE_GENERALIZATION_FINAL.csv"),bootstrap=2000,paired=comparisons))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("dataset","previous","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=20)
    args=parser.parse_args()
    main(**vars(args))
