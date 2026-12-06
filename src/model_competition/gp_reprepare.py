"""Refit a selected spatial law on the exact installation complement, then rebuild C."""
from dataclasses import replace
from pathlib import Path
from src.models.ger_v0.public import Robot
from src.models.ger_probability.geometry import CANONICAL, size_features

import numpy as np


from src.models.ger_probability.geometry import amplitude
from src.models.ger_v0.data import ROOT, digest, json_read
from .formal import verify_artifacts
from .gp_structure_fit import refit_amplitude
from .graph_inputs import load_graph, prepare_graph
from .panels import FitScope
from .pilot import inputs
from .training import record


def rebuild(data, rows, name, folder, spec):
    kind, amp=spec["gp_family"]
    if (kind,amp) != ("K1","A2"):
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
    rng=np.random.default_rng(731)
    for row in rows:
        grid=scope.grid(row)
        _,field=scope.train_labels(row)
        chosen=rng.choice(len(grid.q),64,replace=False)
        cache["q"].append(grid.q[chosen])
        cache["r"].append(field[chosen])
        robot=Robot.from_public(grid.robot_view("full"))
        descriptor=size_features(robot)
        cache["features"].append((np.nan,np.nan) if descriptor is None else descriptor)
        cache["extent"].append(np.ptp(grid.q,axis=0))
        cache["limits"].append(np.ptp(robot.limits,axis=1))
    cache={k:np.stack(v) for k,v in cache.items()}
    kernel,geometry,report={},{},{}
    cuts=dict(meta["cuts"])
    for branch in ("visible","hidden"):
        old_law=meta["kernel"][branch]
        if old_law["family"] != ["K1","A2"] or (kind,amp)!=("K1","A2"):
            raise ValueError("Expected frozen K1+A2")
        features=(cache["features"] if branch=="visible" else np.full_like(cache["features"],np.nan))
        law,pop,power=refit_amplitude(cache,np.arange(len(rows)),branch,old_law,features)
        size=amplitude(law,law["mean"]) if branch=="visible" and np.isfinite(features).any() else pop
        original=getattr(base,branch+"_kernel")
        kernel[branch]=replace(original,scale=size)
        geometry[branch]=dict(base.geometry[branch],amplitude=law,descriptor=CANONICAL,
                              population_scale=pop.tolist())
        report[branch]=dict(old_law,amplitudes={"A2":law}, descriptor=CANONICAL,
                            available=int(np.isfinite(features).all(1).sum()),population_scale=pop.tolist(),
                            power_quantiles=np.quantile(power,[.1,.5,.9],axis=0).tolist(),scale=size.tolist())
    updated=replace(base,visible_kernel=kernel["visible"],hidden_kernel=kernel["hidden"],
                    joint_scale=base.joint_scale,
                    geometry=geometry)
    updated.save(folder/"inputs.npz")
    result=dict(meta,kernel=report,cuts=cuts,input_sha256=digest(folder/"inputs.npz"),
                source_v3_sha256=seal["files"][str(old/"inputs.npz")],geometry=geometry)
    record(folder/"metadata.json",result)
    # Projection prior and graph node/edge moments use nominal features and G/E only.
    # The GP first enters support MAP in fit_allocation. Recompute its complete normal equations.
    prior, nominal_stats = load_graph(old, base)
    prior.baseline = updated
    prepare_graph(scope, updated, meta["scales"], folder, verified_stats=nominal_stats,
                  verified_prior=prior, allocation_workers=spec["allocation_workers"])
