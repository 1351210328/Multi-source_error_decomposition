"""Re-evaluate the frozen C allocation objective without solving for new coefficients."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.model_competition.graph_inputs import REGULARIZATION, load_graph
from src.model_competition.panels import FitScope, partition
from src.model_competition.pilot import FOLDS, inputs
from src.model_competition.preflight import PREPARE_LAUNCH as LAUNCH, release_checks, require
from src.model_competition.tasks import query_targets, train_episodes
from src.model_competition.train_only import verify_fold
from src.model_competition.training import record
from src.models.ger_physics.response import GEOMETRY
from src.models.ger_v0.data import BUDGETS, Production, digest, json_read
from src.models.ger_v0.train import revision


def measure(job):
    name, rank, count = job
    scope, model, scales = scopes[name]
    g_scale, e_scale = (np.array(scales[k]) for k in ("G", "E"))
    pg, pe = 1/g_scale**2, 1/e_scale**2
    scale = np.r_[g_scale, e_scale]
    coefficient = (model.mixing - np.eye(12))[:, :6] * scale[:, None]
    grad = np.zeros_like(coefficient)
    loss = 0.
    tasks = 0
    for index in range(rank, len(scope.train), count):
        row = scope.train[index]
        episodes = train_episodes(scope, row)
        prepared = model.prepare(episodes[0].grid, "full")
        for side, episode in enumerate(episodes):
            budget = BUDGETS[(2*index+side) % len(BUDGETS)]
            posterior = prepared.condition(episode, budget, fit_only=True)
            query = episode.query[:, 0] * len(episode.grid.loads) + episode.query[:, 1]
            design = prepared.design[query]
            g = design[..., :GEOMETRY] @ posterior.mean[:GEOMETRY]
            e = design[..., GEOMETRY:] @ posterior.mean[GEOMETRY:]
            truth, _ = query_targets(scope, row, episode)
            x = np.column_stack((g, e)) / scale
            delta = ((truth[:, :6]-g)*pg - (truth[:, 6:]-e)*pe) / (pg+pe)
            residual = x @ coefficient - delta
            loss += np.sum(residual**2) / len(x)
            grad += x.T @ residual / len(x)
            tasks += 1
    return tasks, loss, grad


if __name__ == "__main__":
    import multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=FOLDS, required=True)
    args = parser.parse_args()
    spec = json_read(LAUNCH)
    release_checks(spec)
    require(spec.get("descriptor") == "flange_sobol128_centered_v1", "Unexpected A2 preparation")
    data = Production(Path(spec["dataset"]))
    name = args.scope
    folder = Path(spec["prerequisites"]) / name
    fit, held = partition(data.records("Train"), FOLDS.index(name)-1)
    verify_fold(folder, fit, held)
    base, meta = inputs(folder, fit)
    model, _ = load_graph(folder, base)
    scales = meta["scales"]
    scopes = {name: (FitScope(data, fit), model, scales)}
    workers = 8
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        rows = list(pool.map(measure, [(name, rank, workers) for rank in range(workers)]))
    n = sum(row[0] for row in rows)
    require(n == len(fit)*2, "Missing fitting tasks")
    ridge = json_read(REGULARIZATION)["allocation_ridge"]
    scale = np.r_[scales["G"], scales["E"]]
    coef = (model.mixing - np.eye(12))[:, :6] * scale[:, None]
    objective = sum(row[1] for row in rows)/n + ridge*np.sum(coef**2)
    stationarity = float(np.max(np.abs(sum(row[2] for row in rows)/n + ridge*coef)))
    require(np.isfinite(objective) and stationarity < 1e-7, "Allocation optimum mismatch")
    record(args.output, dict(scope=name, tasks=n, objective=float(objective),
           normal_residual_max=stationarity, commit=revision(), graph_sha256=digest(folder/"graph.npz")))
