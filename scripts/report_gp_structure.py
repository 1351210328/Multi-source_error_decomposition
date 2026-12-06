"""Paired structure bootstrap and frozen selection from the closed Train GP experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.model_competition.gp_cv import METRICS, PAIRS, BUDGETS, load_data
from src.model_competition.training import record
from src.models.ger_v0.data import json_read, digest


def generate(source, target):
    closed=json_read(source/"closed.json")
    if closed["scores_sha256"]!=digest(source/"scores.npy"):
        raise ValueError("CV score digest changed")
    catalog=json_read(source/"catalog.json")
    scores=np.load(source/"scores.npy",mmap_mode="r")
    clusters=np.array(catalog["structures"])
    models=np.array(catalog["models"])
    length=np.load(source/"length.npy")
    thresholds=np.quantile(length[np.unique(models,return_index=True)[1]],[1/3,2/3])
    size=np.searchsorted(thresholds,length)
    unique=np.unique(clusters)
    folds=[set(s) for s in closed["folds"]]
    if sum(map(len,folds))!=len(unique) or set.union(*folds)!=set(unique):
        raise ValueError("Overlapping or incomplete held structures")
    # Macro average across budgets, tasks, branches only after keeping every panel for reporting.
    profiles=np.array([scores[clusters==g].mean(axis=(0,3)) for g in unique])
    # shape: cluster, branch, candidate, task, metric
    gain=profiles[:,:,:,:,0].mean(axis=(1,3))
    cover=profiles[:,:,:,:,5:8]-[.5,.8,.95]
    miscal=np.abs(cover).mean(axis=(1,3,4))
    es=profiles[:,:,:,:,1].mean(axis=(1,3))
    vs=profiles[:,:,:,:,2].mean(axis=(1,3))
    rng=np.random.default_rng(731)
    samples=rng.integers(0,len(unique),(2000,len(unique)))
    def delta(v,j,i):
        d=v[:,j]-v[:,i]
        return [float(d.mean()),*np.quantile(d[samples].mean(1),[.025,.975]).tolist()]
    # Start simple, accept an added component only on paired predictive evidence.
    order=[("K0","A0"),("K0","A1"),("K0","A2"),("K1","A0"),("K1","A1"),
           ("K1","A2"),("K2","A0"),("K2","A1"),("K2","A2"),("K0","A3"),("K1","A3"),("K2","A3")]
    incumbent=0
    decisions=[]
    for pair in order[1:]:
        j=PAIRS.index(pair)
        n,c,e,v=[delta(x,j,incumbent) for x in (gain,miscal,es,vs)]
        accept=n[2]<0 and c[1]<=.005 and e[1]<=0 and v[1]<=0
        decisions.append(dict(candidate=pair,comparator=PAIRS[incumbent],delta_nll=n,delta_coverage_error=c,
                              delta_es=e,delta_vs=v,accept=bool(accept)))
        if accept: incumbent=j
    target.mkdir(parents=True,exist_ok=False)
    diag=[{b:json_read(source/f"fold{i}_{b}.json") for b in ("visible","hidden")} for i in range(3)]
    summary=dict(commit=closed["commit"],score_sha256=closed["scores_sha256"],candidate=PAIRS[incumbent],
                 size_thresholds_m=thresholds.tolist(),installations=len(clusters),structures=len(unique),
                 folds=closed["folds"],bootstrap=2000,decisions=decisions,laws=diag,metrics=METRICS,
                 deltas_from_baseline={str(p):delta(gain,j,0) for j,p in enumerate(PAIRS)})
    record(target/"GP_MODEL_COMPARISON.json",summary)
    with (target/"GP_SIZE_GENERALIZATION.csv").open("x",encoding="utf8",newline="") as stream:
        table=csv.writer(stream,lineterminator="\n")
        table.writerow(["size","installs","clusters","branch","kernel","amplitude","budget","task",*METRICS])
        for index,name in enumerate(("small","medium","large","all")):
            mask=size==index if name!="all" else np.ones(len(size),bool)
            average=scores[mask].mean(0)
            for (b,j,n,t) in np.ndindex(average.shape[:-1]):
                table.writerow([name,mask.sum(),len(set(clusters[mask])),("visible","hidden")[b],
                                *PAIRS[j],BUDGETS[n],"AB"[t],*map(lambda x:format(x,".8g"),average[b,j,n,t])])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    generate(a.source,a.output)
