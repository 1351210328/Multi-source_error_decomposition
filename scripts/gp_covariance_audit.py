"""Score-only oracle covariance discrepancy on one Train installation per structural cluster.

Cohort model identifiers index the scoring reference only. Deployable policies receive command,
nominal TCP and (when public) joint excursion; no target amplitude enters their predictions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist

from src.model_competition.gp_cv import load_data
from src.model_competition.training import record
from src.models.ger_probability.geometry import amplitude, describe, effective_span
from src.models.ger_v0.data import ROOT, json_read
from src.models.ger_v0.probability import matern32


def conditional(sites, query, xyz, spread, sd, position_only):
    def spatial(a,b):
        d=cdist(a,b)
        return (matern32(d,np.exp(spread))+matern32(d,np.exp(-spread)))/2
    K=spatial(sites,sites)
    cross=spatial(sites,query)
    prior=np.kron(spatial(query,query),np.diag(sd**2))
    if position_only:
        axes=np.broadcast_to(np.eye(3),(len(sites),3,3))
        rotation=np.cross(axes,xyz[:,None,:]*1000).transpose(0,2,1)
        h=np.concatenate((axes,rotation),axis=2)*sd
        obs=(K[:,:,None,None]*np.einsum("iac,jbc->ijab",h,h)).transpose(0,2,1,3).reshape(len(sites)*3,-1)
        cov=(cross[:,:,None,None]*h[:,None,:,:]*sd).transpose(0,2,1,3).reshape(len(sites)*3,-1)
        obs.flat[::len(obs)+1]+=1e-10*obs.diagonal().mean()
        w=solve_triangular(np.linalg.cholesky(obs),cov,lower=True)
        update=w.T@w
    else:
        K.flat[::len(K)+1]+=1e-9
        w=solve_triangular(np.linalg.cholesky(K),cross,lower=True)
        update=np.kron(w.T@w,np.diag(sd**2))
    return np.stack([prior-update,prior-.3**2*update])


def score(job):
    i,cluster,model,held,regime=job
    fold=held if regime=="held" else (held+1)%3
    q,xyz=DATA["all_q"][i],DATA["xyz"][i]
    pool=DATA["queries"][i,0]
    query=DATA["blocks"][i,0,0]
    table=[]
    oracle=TRUTH[model]
    truth_sd=np.repeat([oracle["sigma_translation_mm"],oracle["sigma_rotation_rad"]],3)
    true_x=q/(DATA["limits"][i]*ORACLE_LENGTH)
    for budget in (8,64,512):
        s=np.unique(DATA["support"][i,0,:budget])
        public=np.union1d(pool[pool>=0],s)
        feat,ext,n=describe(q[public],xyz[public])
        for view in ("visible","hidden","position_only"):
            pos=view=="position_only"
            target=conditional(true_x[s],true_x[query],xyz[s],0,truth_sd,pos)
            for kind,a in PAIRS:
                law=LAWS[fold]["hidden" if view=="hidden" else "visible"][kind]
                sd=amplitude(law["amplitudes"][a],feat)
                span=DATA["limits"][i] if view!="hidden" else (effective_span(ext,n,np.array(law["span_prior"]))
                      if law["effective_span"] else np.array(law["joint"]))
                x=q/(span*np.array(law["length"]))
                spread=law["span_uncertainty"]*np.sqrt(8/(8+n)) if view=="hidden" and law["effective_span"] else 0.
                pred=conditional(x[s],x[query],xyz[s],spread,sd,pos)
                np.linalg.cholesky(pred)
                delta=(pred-target).reshape(2,len(query),6,len(query),6)
                for task,t in enumerate("AB"):
                    err=[]
                    for start in (0,3):
                        m=delta[task,:,start:start+3,:,start:start+3]
                        norms=np.sum(m*m,axis=(1,3))
                        err.extend([float(np.sqrt(np.diag(norms).mean())),
                                    float(np.sqrt(norms[~np.eye(len(query),dtype=bool)].mean()))])
                    table.append([cluster,regime,view,budget,t,kind,a,*err,*sd[::3].tolist(),
                                  *truth_sd[::3].tolist()])
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("comparison",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    decision=json_read(args.comparison)
    k,a=decision["candidate"]
    PAIRS=list(dict.fromkeys([("K0","A0"),("K1","A0"),("K0",a if a!="A0" else "A2"),
                              (k,a),("K1",a if a!="A0" else "A2")]))
    catalog=json_read(args.source/"catalog.json")
    DATA=load_data(args.source)
    LAWS=decision["laws"]
    protocol=json_read(ROOT/"configs/generation_parameter_protocol.repeat_shared.production.json")
    TRUTH={m:protocol["parameters"]["r_covariance_by_model"][m] for m in set(catalog["models"])}
    ORACLE_LENGTH=protocol["R"]["length"]
    rng=np.random.default_rng(731)
    structures=np.array(catalog["structures"])
    jobs=[]
    for fold,group in enumerate(decision["folds"]):
        for cluster in group:
            i=int(rng.choice(np.flatnonzero(structures==cluster)))
            for regime in ("held","fitting"):
                jobs.append((i,cluster,catalog["models"][i],fold,regime))
    with ProcessPoolExecutor(12,mp_context=mp.get_context("fork")) as pool:
        tables=list(pool.map(score,jobs))
    import csv
    with args.output.open("x",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["structure","regime","view","budget","task","kernel","amplitude","marginal_t_mm2",
                         "cross_t_mm2","marginal_r_rad2","cross_r_rad2","sd_t","sd_r","reference_sd_t","reference_sd_r"])
        for rows in tables:
            writer.writerows(rows)
