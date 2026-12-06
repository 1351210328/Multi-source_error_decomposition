"""Empirical Bayes prior and query-supervised response allocation on Train."""
from collections import Counter

import numpy as np
from scipy.linalg import solve

from src.model_competition.tasks import query_targets, train_episodes
from src.models.ger_v0.public import BUDGETS
from .model import PhysicsModel
from .response import GEOMETRY, grid_basis


def projection(design, truth, scale, ridge):
    x = (design / scale[None, :, None]).reshape(-1, design.shape[-1])
    y = (truth / scale).ravel()
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += ridge * len(y)
    return solve(gram, x.T @ y, assume_a="pos")


def fit_response(dataset, baseline, scales, config):
    records = dataset.records("Train")
    if len(records) < 2 or any(r.role != "Train" for r in records):
        raise ValueError("Response fitting requires Train installations")
    ridge = config["projection_ridge"]
    shrink = config["covariance_shrinkage"]
    if not (ridge > 0 and 0 < shrink <= 1 and config["allocation_ridge"] > 0):
        raise ValueError("Invalid response regularization")
    params = []
    errors = np.zeros((2, 6))
    for index, record in enumerate(records):
        if index % 250 == 0:
            print("physics prior", index, flush=True)
        grid = dataset.grid(record)
        design = grid_basis(grid, "full")
        if design is None:
            raise ValueError("Full Train prior needs verified nominal inputs")
        # Population fitting uses the complete union of the two query folds, before
        # creating any support requests. No installation parameter is retained.
        labels, _ = dataset.train_labels(record)
        y = labels.reshape(-1, 12)
        g = projection(design[..., :GEOMETRY], y[:, :6], scales["G"], ridge)
        e = projection(design[..., GEOMETRY:], y[:, 6:], scales["E"], ridge)
        z = np.r_[g, e]
        params.append(z)
        error = (y[:, :6] + y[:, 6:] - design @ z).reshape(len(grid.q), len(grid.loads), 6)
        average = error.mean(axis=1)
        local = error.var(axis=1, ddof=1).mean(axis=0)
        errors[0] += (average**2).mean(axis=0) - local / len(grid.loads)
        errors[1] += local
    covariance = np.cov(np.stack(params), rowvar=False)
    covariance = (1-shrink)*covariance + shrink*np.diag(np.diag(covariance))
    covariance.flat[::len(covariance)+1] += config["prior_floor"]**2
    shared, row = errors / len(records)
    model = PhysicsModel(baseline, np.mean(params, axis=0), np.linalg.cholesky(covariance),
                         np.maximum(shared, 0.), np.maximum(row, (1e-3*scales["R"])**2),
                         np.eye(12))

    return fit_allocation(dataset, model, scales, config)


def fit_allocation(dataset, model, scales, config, *, workers=1):
    """Fit the GP-dependent source allocation for an already validated physical prior."""
    records = dataset.records("Train")
    if not np.array_equal(model.mixing, np.eye(12)):
        raise ValueError("Allocation fitting requires the unmixed physical prior")
    scale = np.r_[scales["G"], scales["E"]]
    if workers == 1:
        gram, cross, counts = _allocation_moments(dataset, model, scales, 0, 1)
    else:
        import multiprocessing as mp
        from functools import partial
        # Fork shares only read-only fold data; workers keep their own sufficient statistics.
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_bind_allocation, initargs=(dataset, model, scales)) as pool:
            pieces = pool.map(partial(_allocation_shard, stride=workers), range(workers))
        gram, cross, counts = pieces[0]
        for g, c, n in pieces[1:]:
            gram += g
            cross += c
            counts.update(n)
    gram.flat[::13] += config["allocation_ridge"] * sum(counts.values())
    correction = solve(gram, cross, assume_a="pos") / scale[:, None]
    model.mixing += np.column_stack((correction, -correction))
    return model, {"train_installations": len(records), "support_tasks_by_budget": dict(counts),
                   "deterministic": True, "latent_dimension": len(model.mean),
                   "response_parameters": sum(a.size for a in
                                              (model.mean, model.chol, model.shared, model.row, model.mixing)),
                   "shared_discrepancy": model.shared.tolist(), "row_discrepancy": model.row.tolist()}


def _allocation_moments(dataset, model, scales, start, stride):
    records = dataset.records("Train")
    # Fit the two off-diagonal blocks under exact conservation of the total response.
    gram = np.zeros((12, 12))
    cross = np.zeros((12, 6))
    counts = Counter()
    scale = np.r_[scales["G"], scales["E"]]
    precision_g, precision_e = 1/scales["G"]**2, 1/scales["E"]**2
    for index in range(start, len(records), stride):
        record = records[index]
        if index % 250 == 0:
            print("physics support conditioning", index, flush=True)
        episodes = train_episodes(dataset, record)
        prepared = model.prepare(episodes[0].grid, "full")
        for fold, episode in enumerate(episodes):
            budget = BUDGETS[(2*index+fold) % len(BUDGETS)]
            posterior = prepared.condition(episode, budget, fit_only=True)
            query = episode.query[:, 0] * len(episode.grid.loads) + episode.query[:, 1]
            design = prepared.design[query]
            g = design[..., :GEOMETRY] @ posterior.mean[:GEOMETRY]
            e = design[..., GEOMETRY:] @ posterior.mean[GEOMETRY:]
            labels, _ = query_targets(dataset, record, episode)
            x = np.column_stack((g, e)) / scale
            delta = ((labels[:, :6]-g)*precision_g - (labels[:, 6:]-e)*precision_e)
            delta /= precision_g + precision_e
            gram += x.T @ x / len(x)
            cross += x.T @ delta / len(x)
            counts[budget] += 1
    return gram, cross, counts


def _bind_allocation(dataset, model, scales):
    global _allocation_inputs
    _allocation_inputs = dataset, model, scales


def _allocation_shard(start, stride):
    return _allocation_moments(*_allocation_inputs, start, stride)
