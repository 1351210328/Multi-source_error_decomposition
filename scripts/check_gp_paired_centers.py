"""Train-only integration probe using frozen Phase 3 weights and disjoint installations.

Model statistics produced by this diagnostic never enter formal training or selection.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.model_competition.graph_inputs import load_graph
from src.model_competition.panels import panels, partition
from src.model_competition.pilot import inputs
from src.model_competition.preflight import PREPARE_LAUNCH as LAUNCH
from src.model_competition.tasks import train_episodes
from src.model_competition.training import config_hash, load_state, record
from src.models.ger_neural import NeuralCenter
from src.models.ger_probability import Estimator, centers, condition
from src.models.ger_v0.public import Request
from src.models.ger_v0.data import ROOT, Production, digest, json_read
from src.models.ger_v0.train import revision


@torch.inference_mode()
def probe(archive=None):
    spec=json_read(LAUNCH)
    pilot=Path(json_read(LAUNCH.with_name("plan_prepare_v3.json"))["run"])
    root=Path(spec["prerequisites"])
    data=Production(Path(spec["dataset"]))
    rows=data.records("Train")
    pilot_train,_=panels(data,pilot=True)
    pilot_base,pilot_meta=inputs(pilot/"prerequisites/main",partition(pilot_train,-1)[0])
    catalog=json_read(ROOT/"reports/deep_learning_pretraining_readiness/phase3_short_final/checkpoint_manifest.json")
    frozen={}
    for name in "BEG":
        cfg=dict(spec["tasks"][name]["training"],epochs=6)
        key=config_hash(cfg)
        entry=catalog["trials"][key]["epochs"][-1]
        weights=pilot/"trials"/key/entry["path"]/"main.pt"
        if digest(weights)!=entry["weights"]["main"]:
            raise ValueError("Invalid pilot weights")
        state=load_state(weights)
        if state["identity"]["seed"]!=17 or state["epoch"]!=6:
            raise ValueError("Invalid diagnostic checkpoint")
        frozen[name]=(cfg,state,digest(weights))
    if frozen["G"][1]["identity"]["fallback"]!=frozen["B"][2]:
        raise ValueError("Invalid pilot B fallback")
    skip={r.directory for r in pilot_train}
    measurements=[]
    laws=[]
    projections=[]
    if archive is not None:
        archive.mkdir(exist_ok=False)
    for fold in range(3):
        fit,held=partition(rows,fold)
        held=[r for r in held if r.directory not in skip]
        examples=[held[i] for i in np.linspace(0,len(held)-1,4,dtype=int)]
        folder=root/f"shadow{fold}"
        base,meta=inputs(folder,fit)
        physics,graph=load_graph(folder,base)
        # Preserve the preprocessing actually seen by the pilot neural weights.
        neural_base=replace(base,feature_scale=pilot_base.feature_scale)
        nets={}
        for name,(cfg,state,_) in frozen.items():
            net=NeuralCenter(name,neural_base,pilot_meta["scales"],dict(cfg,graph_stats=graph),
                             physics if name=="G" else None,nets.get("B"))
            net.load_state_dict(state["model"])
            nets[name]=net.eval()
        estimators={}
        for j,row in enumerate(examples):
            episode=train_episodes(data,row)[0]
            ge,r=data.train_labels(row)
            views=("full","no_physical","no_orientation") if archive is None else ("full","no_physical","no_orientation","no_load","native")
            for view in views:
                for n in ((8,) if view in ("no_load","native") else (8,64,512)):
                    request=Request.parse(episode.request(n,"A",view))
                    keys=episode.support[:n]
                    for name,net in nets.items():
                        for mode in ("X6a","X6b"):
                            key=(name,view,mode)
                            if key not in estimators:
                                estimators[key]=Estimator(mode)
                            est=estimators[key]
                            sg,qg=centers(request,net.centers,mode)
                            if j<3:
                                branch="visible" if request.robot.limits is not None else "hidden"
                                est.add(base,request,sg,ge[keys[:,0],keys[:,1]],r[keys[:,0],0],
                                        distance_edges=meta["cuts"][branch])
                                continue
                            stat=est.fit(base)[n]
                            assert stat.normalized
                            both=condition(base,request,sg,qg,stat,mode)
                            laws.append([fold,*key,n,config_hash(stat.to_dict())])
                            ids=np.arange(min(8,len(request.query_q)))
                            if archive is not None:
                                cell=archive/f"{fold}_{name}_{view}_{mode}_{n}.json"
                                record(cell,dict(stat=stat.to_dict(),model=name,fold=fold,seed=17,epoch=6,
                                     gp=digest(folder/"inputs.npz"),weights=frozen[name][2],
                                     fit_ids=[x.directory for x in examples[:3]],holdout=row.directory))
                                keep=np.flatnonzero(np.isin(request.indices,ids))
                                cut=replace(request,query=tuple(request.query[k] for k in keep),
                                            indices=request.indices[keep],query_q=request.query_q[ids])
                                cs,cq=centers(cut,net.centers,mode)
                                block=condition(base,cut,cs,cq,stat,mode)
                                for task in "AB":
                                    whole=both.predict(task).field
                                    partial=block.predict(task).field
                                    dm=whole.mean[ids]-partial.mean
                                    dc=whole.covariance(ids)-partial.covariance()
                                    # Float32 neural centers may change by rounding when batch shapes change.
                                    from src.models.ger_probability.crossfit import kernel_for
                                    sd=kernel_for(base,request)[0].scale
                                    standardized=np.max(np.abs(dm)/sd)
                                    relative=np.max(np.abs(dc)/np.outer(np.tile(sd,len(ids)),np.tile(sd,len(ids))))
                                    if standardized>2e-4 or relative>2e-5:
                                        raise ValueError((name,view,mode,n,task,standardized,relative))
                                    projections.append([fold,name,view,mode,n,task,standardized,relative,digest(cell)])
                            for t,task in enumerate("AB"):
                                field=both.predict(task).field
                                cov=field.covariance(ids)
                                np.linalg.cholesky(cov)
                                y=r[episode.configs[ids],t]
                                logp=field.logpdf(y,ids)
                                if not np.isfinite(logp):
                                    raise FloatingPointError("Invalid block log-density")
                                sd=np.sqrt(field.marginal[ids].diagonal(axis1=1,axis2=2))
                                z=(y-field.mean[ids])/sd
                                measurements.append(dict(fold=fold,model=name,mode=mode,view=view,budget=n,
                                    task=task,mean_rmse=np.sqrt(np.mean((y-field.mean[ids]).reshape(-1,2,3)**2,
                                    axis=(0,2))).tolist(),joint_nll=-logp/(6*len(ids)),
                                    coverage95=float(np.mean(abs(z)<1.95996398454)),
                                    cross_block_norm=float(np.linalg.norm(cov[:6,6:12]))))
    return dict(commit=revision(),pilot_weights={n:x[2] for n,x in frozen.items()},scope="integration only",
                projections=projections,installations=12,fit_per_shadow=3,score_per_shadow=1,stats=laws,measurements=measurements)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    record(a.output,probe(a.archive))
