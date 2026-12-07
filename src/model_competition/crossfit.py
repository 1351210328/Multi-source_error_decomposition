"""Train-only installation OOF extraction. Truth joins happen after public prediction."""
from collections import Counter
from functools import partial
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from src.models.ger_probability import Estimator, centers, local_innovations
from src.models.ger_probability.crossfit import command_groups, group_folds
from src.models.ger_v0.data import BUDGETS, VIEWS, digest
from .evaluation_panel import generator, masked_order
from .panels import partition
from .tasks import train_episodes
from .validation import public_request


def _hash_arrays(arrays):
    value = sha256()
    for name, array in sorted(arrays.items()):
        array = np.ascontiguousarray(array)
        value.update(repr((name, array.shape, array.dtype.str)).encode())
        value.update(array)
    return value.hexdigest()


def _shadow_hash(shadow):
    model, base, cuts = shadow
    arrays = {name: t.detach().cpu().numpy() for name, t in model.state_dict().items()}
    if getattr(base, "geometry", None) is not None:
        arrays["geometry"] = np.frombuffer(json.dumps(base.geometry, sort_keys=True).encode(), dtype="u1")
    arrays.update(joint=base.joint_scale, feature_center=base.feature_scale.center,
                  feature_scale=base.feature_scale.scale, ge_scale=model.ge_scale, y_scale=model.y_scale)
    for branch, kernel in (("visible", base.visible_kernel), ("hidden", base.hidden_kernel)):
        arrays[branch] = np.r_[kernel.length, kernel.eta, kernel.scale, cuts[branch]]
    return _hash_arrays(arrays)


def _archive_observations(request, support, truth, r):
    d, h = local_innovations(request, support)
    if h is None:
        return {"d": d}  # H = I and t = 0 for complete poses.
    h = np.stack(h)
    delta = truth - support
    perturbation = delta[:, :6] + delta[:, 6:] + r
    remainder = np.asarray(d) - np.einsum("ijk,ik->ij", h, perturbation)
    return {"d": np.asarray(d), "H": h, "t": remainder}


def _support_keys(episode, directory, view, n):
    rows = episode.support[:n, :2]
    if view in ("no_load", "native"):
        order = generator(directory, episode.fold, f"support{n}").permutation(n)
        return rows[order]
    return rows


def _installation(job, *, data, shadows, out, mode, view, scheme, archive_queries, archive_support, budgets=BUDGETS):
    index, record, fold, half, weight = job
    model, base, cuts = shadows[fold]
    episodes = train_episodes(data, record)
    estimator = Estimator(mode, scheme)
    lineage = {"index": index, "directory": record.directory, "fold": fold, "half": half}
    archive = {}
    hashes = []
    started = time.perf_counter()
    for episode in episodes:
        if view in ("no_load", "native"):
            episode = masked_order(episode, record.directory)
        opposite = episodes[1-episode.fold]
        permitted = set(map(tuple, opposite.query))
        # Build a prediction-only pass before joining any supervision. The fast
        # X6a adapter reads through a fold-local SupportPoses capability.
        results = []
        prefixes = None
        if budgets == BUDGETS and mode == "X6a" and view not in ("native", "no_load") and hasattr(model, "prefix_centers"):
            prefixes = model.prefix_centers(episode, episode.support[:BUDGETS[-1]], view)
        for request in public_request(episode, view, record.directory, budgets):
            keys = _support_keys(episode, record.directory, view, len(request.support))
            if not permitted.issuperset(map(tuple, keys)):
                raise ValueError("OOF support lacks the opposite-fold query evidence")
            if prefixes is not None:
                support, query = prefixes[len(keys)]
            elif mode == "X6a" and hasattr(model, "centers_fold"):
                rows = np.column_stack((keys, np.zeros(len(keys), dtype=keys.dtype)))
                support, query = model.centers_fold(episode, rows, view)
            else:
                support, query = centers(request, model.centers, mode)
            if query.shape != (len(episode.query), 12) or not np.isfinite(query).all():
                raise ValueError("Invalid OOF query predictions")
            results.append((request, keys, support, query))
        if episode.fold == 0:
            ge, r = data.train_labels(record)
            lineage["truth"] = _hash_arrays({"ge": ge, "r": r})
            if archive_support or archive_queries:
                archive.update(ge=ge, r=r, q=episode.grid.q)
        prefix = f"f{episode.fold}_"
        if archive_queries:
            archive[prefix + "query"] = episode.query
        for request, keys, support, query in results:
            q, load = keys.T
            n = len(q)
            branch = "visible" if request.robot.limits is not None else "hidden"
            estimator.add(base, request, support, ge[q, load], r[q, 0],
                          weight=weight/2, distance_edges=cuts[branch])
            predicted = {"support_keys": keys, "query_keys": episode.query,
                         "support": support, "query": query}
            hashes.append(_hash_arrays(predicted))
            tag = prefix + f"n{n}_"
            if archive_queries:
                archive[tag + "query_ge"] = query
            if archive_support:
                archive[tag + "keys"] = keys
                archive[tag + "support_ge"] = support
                if mode == "X6b":
                    unique, inverse, _ = command_groups(request)
                    archive[tag + "group"] = group_folds(unique)[inverse]
                detail = _archive_observations(request, support, ge[q, load], r[q, 0])
                archive.update({tag + name: value for name, value in detail.items()})
    lineage["elapsed_s"] = time.perf_counter() - started
    lineage["predictions"] = hashes
    if archive:
        path = out / f"oof_{index:05d}.npz"
        with path.open("xb") as stream:
            np.savez(stream, **archive)
        lineage["archive"] = path.name
        lineage["archive_sha256"] = digest(path)
        lineage["bytes"] = path.stat().st_size
    return lineage, estimator


def _init_worker(callback):
    global _worker
    torch.set_num_threads(1)
    _worker = callback


def _run(job):
    return _worker(job)


def _extract(callback, jobs, workers):
    if workers == 1:
        yield from map(callback, jobs)
    else:
        context = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with context.Pool(workers, initializer=_init_worker, initargs=(callback,)) as pool:
            yield from pool.imap(_run, jobs)


def _write(path, values):
    with path.open("x", encoding="utf8") as stream:
        json.dump(values, stream, allow_nan=False, sort_keys=True, indent=2)


def _save_moments(path, halves):
    # Preserve the independent halves, including regression/variance normal
    # equations, so either direction of the closure check can be reconstructed.
    arrays = {}
    for (fold, half), estimator in halves.items():
        for budget, cell in estimator.cells.items():
            for name, value in vars(cell).items():
                arrays[f"f{fold}_h{half}_n{budget}_{name}"] = value
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def estimate(data, train, shadows, base, cuts, out, workers=1, mode="X6a", view="full",
             scheme="C", *, archive_queries=False, archive_support=False, budgets=BUDGETS):
    """Each shadow is (CPU eval center, complementary Train base, complementary cuts).

    Keep all checkpoints and the deployment release. By default each install has
    a digest of every fold/budget key and prediction for deterministic replay.
    Optional raw evidence is local to the server and written exclusively.
    """
    train = list(train)
    catalog = {r.directory: r for r in data.records("Train")}
    if (workers < 1 or len(shadows) != 3 or view not in VIEWS or len(train) < 3
            or any(r.role != "Train" or catalog.get(r.directory) != r for r in train)):
        raise ValueError("Invalid Train OOF scope")
    if len({id(m) for m, _, _ in shadows}) != 3:
        raise ValueError("Three distinct shadow models required")
    for model, _, _ in shadows:
        if model.training or any(t.device.type != "cpu" for t in model.parameters()):
            raise ValueError("Shadows must be in CPU eval mode")
    merged = Estimator(mode, scheme)
    jobs = []
    counts = Counter(r.signature for r in train)
    training_keys = []
    for fold in range(3):
        fit_records, held = partition(train, fold)
        training_keys.append(sha256("\n".join(r.directory for r in fit_records).encode()).hexdigest())
        ranks = Counter()
        for record in held:
            half = ranks[record.signature] % 2
            ranks[record.signature] += 1
            jobs.append((len(jobs), record, fold, half, 1. / counts[record.signature]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"OOF output already in use: {out}")
    _write(out / "started.json", dict(mode=mode, view=view, scheme=scheme, budgets=budgets,
                                      fits=training_keys, shadows=list(map(_shadow_hash, shadows)),
                                      target_cuts={k: np.asarray(v).tolist() for k, v in cuts.items()},
                                      archive_queries=archive_queries, archive_support=archive_support))
    callback = partial(_installation, data=data, shadows=shadows, out=out, mode=mode, view=view,
                       scheme=scheme, archive_queries=archive_queries, archive_support=archive_support, budgets=budgets)
    halves = {}
    start = time.perf_counter()
    try:
        with (out / "installations.jsonl").open("x", encoding="utf8") as stream:
            seen = 0
            for row, partial_fit in _extract(callback, jobs, workers):
                if row["index"] != seen or tuple(partial_fit.cells) != budgets:
                    raise ValueError("Incomplete or unordered OOF statistics")
                seen += 1
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                merged.merge(partial_fit)
                key = row["fold"], row["half"]
                if key not in halves:
                    halves[key] = Estimator(mode, scheme)
                halves[key].merge(partial_fit)
        if seen != len(train):
            raise ValueError("Incomplete OOF installation coverage")
        stats = merged.fit(base)
        _write(out / "stats.json", {n: s.to_dict() for n, s in stats.items()})
        _save_moments(out / "moments.npz", halves)
        hashes = {name: digest(out / name) for name in
                  ("started.json", "installations.jsonl", "stats.json", "moments.npz")}
        _write(out / "ledger.json", dict(status="complete", installations=seen, sha256=hashes,
                                          requests=seen*2*len(budgets), seconds=time.perf_counter()-start))
        return stats
    except Exception as error:
        _write(out / "failed.json", dict(error=repr(error), seconds=time.perf_counter()-start))
        raise
