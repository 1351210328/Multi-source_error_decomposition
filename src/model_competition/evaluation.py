"""Validation execution. Each installation is an independent resumable unit."""
from copy import copy
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from src.models.ger_v0.data import BUDGETS, VIEWS
from .evaluation_panel import compositions, generator, masked_order, support_stats
from .evaluation_scores import Oracle, Panel, physical, point, train_bins, mechanics
from .tasks import SupportPoses

CELLS = (*VIEWS, "spread_wide", "spread_narrow", "clustered_wide", "clustered_narrow")
_WORK = {}


def quantile_knots(samples):
    """Equal-mass quantile endpoints for rigorous bounds on the pooled empirical CDF."""
    values = np.concatenate(samples)
    weights = np.concatenate([np.full(len(x), 1/(len(x)*len(samples))) for x in samples])
    order = np.argsort(values, axis=0)
    cdf = np.cumsum(weights[order], axis=0)
    ordered = np.take_along_axis(values, order, axis=0)
    grid = np.linspace(0., 1., 201)
    idx = np.stack([np.searchsorted(col, grid) for col in cdf.T], axis=1)
    return np.take_along_axis(ordered, np.minimum(idx, len(values)-1), axis=0)


def summarize(scores, observations):
    result = {}
    for key in scores[0]:
        arrays = [sample[key] for sample in scores]
        result[key] = np.max(arrays, axis=0) if key == "closure_max" else np.mean(arrays, axis=0)
    result["knots"] = quantile_knots(observations)
    if any(not np.isfinite(a).all() for a in result.values()):
        raise ValueError("Invalid Validation statistic")
    return result


def evaluate_pair(name, prepared, public, episode, keys, truth, panel, oracle, scales, thresholds):
    start = time.perf_counter()
    context = prepared.condition(public, len(keys), support=keys)
    common_time = time.perf_counter() - start
    previous = None
    for repeat, task in enumerate(("A", "B")):
        start = time.perf_counter()
        prediction = context.predict(task)
        inference = time.perf_counter() - start
        result, pose = point(episode, prediction, truth, repeat, name == "B0")
        result["time_s"] = np.array([common_time, inference])
        if name != "B0":
            if previous is not None and (
                    not np.array_equal(previous.g_hat, prediction.g_hat) or
                    not np.array_equal(previous.e_hat, prediction.e_hat)):
                raise ValueError("A/B system prediction changed")
            previous = prediction
            actual = truth["R"][episode.configs, repeat]
            probabilistic, sd, cross = panel.probability(
                prediction.field, actual, scales["R"], oracle, repeat, truth["R"][episode.configs, 1])
            if repeat == 0:
                paired_cross = cross
            result["r1_r2_moments"] = paired_cross
            result.update(probabilistic)
            if thresholds is not None:
                result.update(physical(episode, truth, prediction, repeat, thresholds))
                if hasattr(context, "uncertainty"):
                    diagnostic = context.uncertainty(task, [0])
                    if not diagnostic["fallback"]:
                        result["posterior_variances"] = np.stack([
                            *diagnostic["ge_cov"].diagonal().reshape(2, 6),
                            diagnostic["r_cov"].diagonal(), diagnostic["y_cov"].diagonal(),
                            diagnostic["ge_r_cross"][:6].diagonal(),
                            diagnostic["ge_r_cross"][6:].diagonal()])
            # Every q has six load rows, so expanding SD here preserves CDF weights.
            pose = np.column_stack([pose, sd[episode.indices]])
        yield task, result, pose


def installation(index):
    data = _WORK["dataset"]
    record = _WORK["records"][index]
    target = _WORK["detail"] / record.directory
    if (target / "complete.json").exists():
        return index
    if target.exists():
        raise FileExistsError(target)
    temp = _WORK["detail"] / uuid4().hex
    temp.mkdir()
    grid = data.grid(record, observations=True)
    _, torque = mechanics(grid)
    torque_bins = np.searchsorted(_WORK["thresholds"]["torque_nm"], torque)
    folds = data.episodes(record, grid)
    truth = data.validation_labels(record)
    if len(folds) != 2 or sum(len(x.query) for x in folds) != 2400:
        raise ValueError("Expected complete paired folds")
    panels, choices, masked, inputs = [], [], [], []
    keys = {}
    for f, episode in enumerate(folds):
        other = folds[1-f]
        panel = Panel(episode, _WORK["cuts"], np.random.SeedSequence([_WORK["seed"], index, f]))
        panels.append(panel)
        keys[f"blocks_{f}"] = panel.blocks
        keys[f"query_{f}"] = episode.query
        keys[f"pairs_{f}"] = panel.indices
        keys[f"pair_counts_{f}"] = panel.count
        masked.append(masked_order(episode, record.directory))
        keys[f"masked_query_{f}"] = masked[-1].query
        inputs.append(replace(grid, actual=SupportPoses(grid.actual, other.query)))
        choices.append([compositions(episode, other, record.directory, s) for s in range(5)])
        keys[f"native_{f}"] = episode.support
        for s, group in enumerate(choices[-1]):
            for name, rows in group.items():
                keys[f"{name}_{f}_{s}"] = rows
    with (temp / "panel.npz").open("xb") as stream:
        np.savez_compressed(stream, **keys)
    unavailable = []
    for view in VIEWS:
        public_inputs = [replace(g, robot=g.robot_view(view)) for g in inputs]
        if view in ("native", "no_load"):
            public_inputs = [replace(g, loads=np.full_like(g.loads, np.nan, dtype=float),
                                     com=np.full_like(g.com, np.nan, dtype=float)) for g in public_inputs]
        prepared = [{name: model.prepare(public_grid, view)
                     for name, model in _WORK["candidates"].items()} for public_grid in public_inputs]
        for cell in ((view, *CELLS[len(VIEWS):]) if view == "full" else (view,)):
            arrays = {}
            for b, budget in enumerate(BUDGETS):
                scores, observations = {}, {}
                stats = []
                count = 1 if cell == view else 5
                if count == 5 and any(len(group[cell]) < budget for fold in choices for group in fold):
                    unavailable.append([cell, budget, [len(x.query)//6 for x in folds]])
                    continue
                for f in range(2):
                    hidden = view in ("no_load", "native")
                    episode = masked[f] if hidden else folds[f]
                    public = copy(episode)
                    public.grid = public_inputs[f]
                    del public.coordinates
                    episode = copy(episode)
                    episode.torque_bins = torque_bins
                    for s in range(count):
                        rows = episode.support if count == 1 else choices[f][s][cell]
                        support = rows[:budget]
                        if hidden:
                            support = generator(record.directory, f, f"support{budget}").permutation(support)
                        if (len(support) != budget or np.any(support[:, 2]) or
                                len(np.unique(support, axis=0)) != budget or
                                (count == 5 and len(np.unique(support[:, 0])) != (budget + 2)//3)):
                            raise ValueError("Invalid support prefix")
                        public.support = support
                        stats.append(support_stats(episode, support))
                        oracle = Oracle(episode, support, record.model, truth)
                        for name, model in prepared[f].items():
                            thresholds = None
                            if cell == "full":
                                thresholds = np.asarray(_WORK["thresholds"]["source"])
                            for task, result, sample in evaluate_pair(
                                    name, model, public, episode, support, truth, panels[f], oracle,
                                    _WORK["scales"], thresholds):
                                key = name, task
                                scores.setdefault(key, []).append(result)
                                observations.setdefault(key, []).append(sample)
                arrays.setdefault("support", np.full((len(BUDGETS), len(stats[0])), np.nan))[b] = np.mean(stats, 0)
                for (name, task), values in scores.items():
                    summary = summarize(values, observations[name, task])
                    for key, value in summary.items():
                        label = f"{name}/{key}"
                        if label not in arrays:
                            arrays[label] = np.full((len(BUDGETS), 2, *value.shape), np.nan)
                        arrays[label][b, int(task == "B")] = value
            dtype = [(key, "f8", value.shape[1:]) for key, value in arrays.items()]
            packed = np.empty(len(BUDGETS), dtype=dtype)
            for key, value in arrays.items():
                packed[key] = value
            with (temp / f"{cell}.npy").open("xb") as stream:
                np.save(stream, packed, allow_pickle=False)
    import resource
    (temp / "complete.json").write_text(json.dumps({
        "index": index, "unavailable": unavailable,
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}), encoding="utf8")
    temp.rename(target)
    return index


def run(dataset, candidates, scales, cuts, output, seed, workers=1):
    from .evaluation_report import compare
    output = Path(output)
    records = dataset.records("Validation")
    if len(records) != 2120 or any(r.role != "Validation" for r in records):
        raise ValueError("Full merged Validation required")
    detail = output / "detail"
    detail.mkdir(parents=True, exist_ok=True)
    registry = detail / "registry.json"
    signature = dict(seed=seed, names=list(candidates), records=[r.directory for r in records],
                     cuts=np.asarray(cuts).tolist(), fingerprint=dataset.fingerprint,
                     scales={k: np.asarray(v).tolist() for k, v in scales.items()})
    if registry.exists():
        saved = json.loads(registry.read_text(encoding="utf8"))
        thresholds = saved.pop("thresholds")
        if saved != signature:
            raise ValueError("Run registry mismatch")
    else:
        thresholds = train_bins(dataset)
        with registry.open("x", encoding="utf8") as stream:
            json.dump(dict(**signature, thresholds=thresholds), stream, allow_nan=False)
    _WORK.update(dataset=dataset, candidates=candidates, scales=scales, cuts=cuts,
                 detail=detail, seed=seed, records=records, thresholds=thresholds)
    try:
        if workers == 1:
            for index in range(len(records)):
                installation(index)
                print(f"Validation {index+1}/{len(records)}", flush=True)
        else:
            with mp.get_context("fork").Pool(workers) as pool:
                for done, _ in enumerate(pool.imap_unordered(installation, range(len(records))), 1):
                    print(f"Validation {done}/{len(records)}", flush=True)
    finally:
        _WORK.clear()
    return compare(output, records, list(candidates), scales, seed, thresholds)
