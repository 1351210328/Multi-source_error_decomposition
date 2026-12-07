"""Fixed Validation panels. Workers receive public inference callbacks only."""
from dataclasses import replace
from functools import partial
import multiprocessing as mp
from types import SimpleNamespace

import numpy as np

from src.models.ger_v0.data import BUDGETS, VIEWS
from src.models.ger_v0.public import Observation, Request, Robot, Row
from .evaluation_panel import generator, masked_order
from .evaluation_scores import Panel
from .metrics import score_pair
from .tasks import SupportPoses


def baseline_pair(model, request):
    """Score archived A/C/D without re-reading assets or re-fitting any parameter."""
    from src.models.ger_neural.graph import available, chain
    from src.models.ger_physics.model import PhysicsModel, Prepared
    from src.models.ger_physics.response import basis
    from src.models.ger_v0.model import EpisodePrediction, Model, features
    from src.models.ger_v0.probability import ConditionedSupport

    if not isinstance(request, Request):
        raise TypeError("Expected a parsed public Request")
    rows = request.support + request.query
    n = len(request.support)
    robot = request.robot
    q = np.stack([r.q for r in rows])
    if isinstance(model, Model):
        span, kernel = model.joint_scale, model.hidden_kernel
        if robot.limits is not None:
            span, kernel = np.ptp(robot.limits, axis=1), model.visible_kernel
        if getattr(model, "geometry", None) is not None:
            from src.models.ger_probability.crossfit import kernel_for
            kernel, span = kernel_for(model, request)
        system = model.system(features(rows, robot))
        center = system[:n, :6] + system[:n, 6:]
    elif isinstance(model, PhysicsModel):
        mass = np.asarray([np.nan if r.mass is None else r.mass.item() for r in rows])
        com = np.stack([np.full(3, np.nan) if r.com is None else r.com for r in rows])
        design = None
        if available(robot, mass, com):
            fields = dict(nominal_chain=chain(robot), link_mass_kg=robot.features[202:208],
                          link_com_body_m=robot.features[209:227].reshape(6, 3))
            raw = {name: dict(value=value, mask=True) for name, value in fields.items()}
            design = basis(raw, q, mass, com)
        fallback = None if design is not None else model.baseline.system(features(rows, robot))
        prepared = Prepared(model, robot, design, fallback, None)
        center = prepared.center(np.arange(n))
    else:
        raise TypeError("Expected frozen A, C or D")
    observed = [obs.local_model(row.tcp, c) for obs, row, c in
                zip(request.observations, request.support, center, strict=True)]
    if isinstance(model, Model):
        support = ConditionedSupport(kernel, q[:n] / span, observed, model.shared_error, model.row_error)
        context = EpisodePrediction(request, system[n:], support, span)
    else:
        post = prepared.infer(np.arange(n), q[:n], observed, request.query_q, (q, np.stack([r.tcp[:3,3] for r in rows])))
        context = prepared.result(post, np.arange(n, len(rows)), request.indices)
    return context.predict("A"), context.predict("B")


def public_request(episode, view, directory, budgets=BUDGETS):
    """Materialize the audited rows once, then select the exact observed prefix."""
    grid = episode.grid
    hidden = view in ("native", "no_load")
    robot = Robot.from_public(grid.robot_view(view))
    flange = view not in ("native", "no_physical") and grid.robot.get("nominal_chain", {}).get("mask")

    def row(q, load):
        nominal = grid.nominal[q, load].copy()
        return Row(grid.q[q].copy(), nominal, nominal if flange else None,
                   None if hidden else np.asarray(grid.loads[load]).copy(),
                   None if hidden else grid.com[load].copy())

    support = episode.support[:max(BUDGETS)]
    if (len(support) != max(BUDGETS) or np.any(support[:, 2])
            or len(np.unique(support, axis=0)) != len(support)
            or np.intersect1d(support[:, 0], episode.configs).size):
        raise ValueError("Incomplete or overlapping Validation support")
    rows = tuple(row(q, load) for q, load, _ in support)
    observations = []
    for q, load, sweep in support:
        pose = grid.actual[q, load, sweep]
        rotation = None if view == "no_orientation" else pose[:3, :3].copy()
        observations.append(Observation(pose[:3, 3].copy(), rotation))
    base = Request("A", robot, (), (), tuple(row(*key) for key in episode.query),
                   episode.indices.copy(), grid.q[episode.configs].copy())
    for budget in budgets:
        order = np.arange(budget)
        if hidden:
            order = generator(directory, episode.fold, f"support{budget}").permutation(order)
        yield replace(base, support=tuple(rows[i] for i in order),
                      observations=tuple(observations[i] for i in order))


def prefix_predictions(episode, view, predict):
    """Expose first-repeat prefix observations only to vectorized feature extraction."""
    if (view in ("native", "no_load") or getattr(predict, "mode", None) != "X6a"
            or not hasattr(predict, "from_centers")):
        return None
    grid = episode.grid
    support = episode.support[:BUDGETS[-1]]
    visible = SupportPoses(grid.actual, support[:, :2])
    if view == "no_orientation":
        visible._first[..., :3, :3] = np.nan
    public_grid = replace(grid, robot=grid.robot_view(view), actual=visible)
    public = SimpleNamespace(grid=public_grid, query=episode.query.copy(), configs=episode.configs.copy())
    return predict.network.prefix_centers(public, support, view, with_factor=True)


def installation(data, record, index, predict, reference, view="full", independent=False, budgets=BUDGETS):
    if record.role != "Validation" or view not in VIEWS:
        raise ValueError("Expected an audited Validation record and a known view")
    grid = data.grid(record, observations=True)
    folds = data.episodes(record, grid)
    if len(folds) != 2 or sum(len(ep.query) for ep in folds) != 2400:
        raise ValueError("Incomplete Validation folds")
    truth = data.validation_labels(record)
    fold_stats = []
    for episode in folds:
        if view in ("native", "no_load"):
            episode = masked_order(episode, record.directory)
        panel = Panel(episode, reference["cuts"], np.random.SeedSequence([731, index, episode.fold]))
        scores = []
        predictions = prefix_predictions(episode, view, predict) if budgets == BUDGETS else None
        for request in public_request(episode, view, record.directory, budgets):
            if predictions is None:
                prediction = predict(request)
            else:
                prediction = predict.from_centers(request, *predictions[len(request.support)])
            core, aux = score_pair(episode, truth, prediction, panel, reference,
                                   independent=independent)
            scores.append(dict(core=core, **aux))
        fold_stats.append({key: np.stack([row[key] for row in scores]) for key in scores[0]})
    return {key: (fold_stats[0][key] + fold_stats[1][key]) / 2 for key in fold_stats[0]}


def _init_worker(callback):
    global _worker
    _worker = callback


def _run(job):
    return _worker(*job)


def evaluate(data, records, predict, reference, workers=1, view="full", *, independent=False, budgets=BUDGETS):
    """Return flat, allow_pickle=False compatible installation statistics.

    Use the global catalog position even on the 424 panel, so a complement can
    be combined without changing random draws. Multiprocess callbacks run on CPU.
    """
    catalog = {rec.directory: i for i, rec in enumerate(data.records("Validation"))}
    records = list(records)
    ids = np.array([rec.directory for rec in records])
    if not records or len(set(ids)) != len(records) or workers < 1:
        raise ValueError("Empty or duplicated evaluation panel or invalid worker count")
    jobs = [(record, catalog[record.directory]) for record in records]
    callback = partial(installation, data, predict=predict, reference=reference,
                       view=view, independent=independent, budgets=budgets)
    if workers == 1:
        stats = [callback(*job) for job in jobs]
    else:
        context = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with context.Pool(workers, initializer=_init_worker, initargs=(callback,)) as pool:
            stats = list(pool.imap(_run, jobs))
    arrays = {key: np.stack([s[key] for s in stats]) for key in stats[0]}
    return dict(ids=ids, models=np.array([rec.model for rec in records]), **arrays)


def combine(panels, records):
    """Merge cached and complementary rows after the caller verifies run hashes."""
    ids = np.concatenate([panel["ids"] for panel in panels]).tolist()
    expected = [rec.directory for rec in records]
    if (len(ids) != len(set(ids)) or len(ids) != len(expected) or set(ids) != set(expected)
            or any(panel.keys() != panels[0].keys() for panel in panels)):
        raise ValueError("Validation rows cannot be combined")
    positions = {key: i for i, key in enumerate(ids)}
    order = [positions[key] for key in expected]
    result = {k: np.concatenate([p[k] for p in panels])[order] for k in panels[0]}
    if not np.array_equal(result["models"], [rec.model for rec in records]):
        raise ValueError("Invalid paired Validation labels")
    return result
