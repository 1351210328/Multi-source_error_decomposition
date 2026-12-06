"""Fit only the graph's fold-local physics nuisance parameters and nominal moments."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from src.models.ger_neural import fit_graph_stats
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_physics.train import fit_response, fit_allocation
from src.models.ger_v0.data import ROOT, digest, json_read
from src.models.ger_v0.train import write_json

from .panels import FitScope

REGULARIZATION = ROOT / "configs/model_competition/C.json"


def input_hash(base):
    checksum = sha256()
    if getattr(base,"geometry",None) is not None:
        checksum.update(json.dumps(base.geometry, sort_keys=True).encode())
    for kernel in (base.visible_kernel, base.hidden_kernel):
        checksum.update(np.asarray(np.r_[kernel.length, kernel.eta, kernel.scale], dtype="<f8").tobytes())
    for values in (base.feature_scale.center, base.feature_scale.scale, base.joint_scale):
        checksum.update(np.asarray(values, dtype="<f8").tobytes())
    return checksum.hexdigest()


def prepare_graph(scope, base, scales, folder, *, verified_stats=None, verified_prior=None, allocation_workers=1):
    if not isinstance(scope, FitScope) or len(scope.by_key) != len(scope.train):
        raise ValueError("Expected a unique Train fitting complement")
    folder = Path(folder)
    keys = sha256("\n".join(r.directory for r in scope.train).encode()).hexdigest()
    metadata = folder / "metadata.json"
    if metadata.exists() and json_read(metadata)["fit_hash"] != keys:
        raise ValueError("Graph and input training folds do not match")
    if any((folder / name).exists() for name in ("graph.npz", "graph_stats.json", "graph_receipt.json")):
        raise FileExistsError("Graph prerequisites already exist")
    started = perf_counter()
    stats = (fit_graph_stats(scope.grid(r) for r in scope.records("Train"))
             if verified_stats is None else verified_stats)
    inputs = {name: np.asarray(value, dtype=float) for name, value in scales.items()}
    config = json_read(REGULARIZATION)
    if verified_prior is None:
        physics, report = fit_response(scope, base, inputs, config)
    else:
        verified_prior.mixing = np.eye(12)
        physics, report = fit_allocation(scope, verified_prior, inputs, config, workers=allocation_workers)
    for a in (physics.mean, physics.chol, physics.shared, physics.row, physics.mixing, *stats.values()):
        if not np.isfinite(a).all():
            raise FloatingPointError("Non-finite graph inputs")
    physics.save(folder / "graph.npz")
    write_json(folder / "graph_stats.json", stats)
    receipt = dict(fit_hash=keys, inputs=input_hash(base), config_sha256=digest(REGULARIZATION),
                   graph_sha256=digest(folder / "graph.npz"), stats_sha256=digest(folder / "graph_stats.json"),
                   seconds=perf_counter()-started, fit=report)
    write_json(folder / "graph_receipt.json", receipt)
    return receipt


def load_graph(folder, base):
    folder = Path(folder)
    receipt = json_read(folder / "graph_receipt.json")
    if (receipt["inputs"] != input_hash(base) or receipt["config_sha256"] != digest(REGULARIZATION)
            or receipt["graph_sha256"] != digest(folder / "graph.npz")
            or receipt["stats_sha256"] != digest(folder / "graph_stats.json")):
        raise ValueError("Graph dependency fingerprint mismatch")
    return PhysicsModel.load(folder / "graph.npz", base), json_read(folder / "graph_stats.json")
