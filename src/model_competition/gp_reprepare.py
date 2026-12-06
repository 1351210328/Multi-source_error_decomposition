"""Refit a selected spatial law on the exact installation complement, then rebuild C."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from src.models.ger_probability.geometry import amplitude, describe, effective_span
from src.models.ger_v0.data import ROOT, digest, json_read
from src.models.ger_v0.probability import Kernel
from .formal import verify_artifacts
from .gp_structure_fit import fit
from .graph_inputs import prepare_graph
from .panels import FitScope
from .pilot import inputs
from .training import record


def rebuild(data, rows, name, folder, spec):
    kind, amp=spec["gp_family"]
    if kind not in ("K0","K1","K2") or amp not in ("A0","A1","A2","A3"):
        raise ValueError("Unknown or oracle-only GP policy")
    old_root=Path(spec["reuse"]["directory"])
    seal=json_read(ROOT/spec["reuse"]["seal"])
    old=old_root/name
    expected=seal["files"][str(old/"hashes.json")]
    if digest(old/"hashes.json")!=expected:
        raise ValueError("Unverified v2 input scale receipt")
    verify_artifacts(json_read(old/"hashes.json"))
    base,meta=inputs(old,rows)
    scope=FitScope(data,rows)
    cache={k:[] for k in ("q","r","features","limits","extent")}
    grids=[]
    rng=np.random.default_rng(731)
    for row in rows:
        grid=scope.grid(row)
        _,field=scope.train_labels(row)
        chosen=rng.choice(len(grid.q),64,replace=False)
        cache["q"].append(grid.q[chosen])
        cache["r"].append(field[chosen])
        features,extent,_=describe(grid.q,grid.nominal[:,0,:3,3])
        cache["features"].append(features)
        cache["extent"].append(extent)
        cache["limits"].append(np.ptp(grid.robot["joint_limits_rad"]["value"],axis=1))
        grids.append(grid.q)
    cache={k:np.stack(v) for k,v in cache.items()}
    kernel={}
    geometry={}
    report={}
    cuts=dict(meta["cuts"])
    for branch in ("visible","hidden"):
        model=fit(cache,np.arange(len(rows)),branch,[kind])[kind]
        law=model["amplitudes"][amp]
        size=amplitude(law,law["mean"])
        length=np.array(model["length"])
        kernel[branch]=Kernel(float(length[0]) if len(length)==1 else length,.3,size)
        geometry[branch]={key:model[key] for key in ("span_prior","effective_span","span_uncertainty")}
        geometry[branch]["amplitude"]=law
        report[branch]=dict(model,installations=len(rows),converged=True,eta_fixed=True,eta=.3,
                            scale=size.tolist(),family=[kind,amp])
        if branch=="hidden" and model["effective_span"]:
            prior=np.array(model["span_prior"])
            distances=[pdist(q/effective_span(ext,len(q),prior)) for q,ext in zip(grids,cache["extent"])]
            cuts[branch]=np.quantile(np.concatenate(distances),[1/3,2/3],overwrite_input=True).tolist()
    updated=replace(base,visible_kernel=kernel["visible"],hidden_kernel=kernel["hidden"],
                    joint_scale=(np.std(cache["q"].reshape(-1,6),axis=0) if kind=="K0" else base.joint_scale),
                    geometry=geometry)
    updated.save(folder/"inputs.npz")
    result=dict(meta,kernel=report,cuts=cuts,input_sha256=digest(folder/"inputs.npz"),
                reused_v2_sha256=seal["files"][str(old/"inputs.npz")],geometry=geometry)
    record(folder/"metadata.json",result)
    prepare_graph(scope,updated,meta["scales"],folder,verified_stats=json_read(old/"graph_stats.json"))
