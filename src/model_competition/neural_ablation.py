"""Configuration binding and fixed-weight controls for the neural competition."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import re

import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform

from src.models.ger_probability import centers, condition
from src.models.ger_probability.crossfit import kernel_for
from src.models.ger_v0.data import ROOT, BUDGETS, VIEWS, json_read
from src.models.ger_v0.probability import ConditionalField, matern32

CONFIG = ROOT / "configs/deep_learning_competition/ablations.json"


def catalogue():
    settings = json_read(CONFIG)
    rows = settings["variants"]
    rules = {row["id"]: row for row in rows}
    counts = Counter(row["priority"] for row in rows)
    if len(rules) != 42 or counts != dict(required=32, conditional=3, optional=7):
        raise ValueError("Incomplete or duplicate ablation catalogue")
    return rules


def bind(code, model, parent, checkpoint, *, value=None, matched=None):
    """Materialize one change against a pinned parent, never a chain of ablations."""
    rule = catalogue()[code]
    protocol = json_read(CONFIG.with_name(json_read(CONFIG)["protocol"]))
    if (model not in ("B", "E", "F", "G") or rule["parent"] not in (model, "each")
            or parent.get("ablation") or not re.fullmatch("[a-f0-9]{64}", checkpoint)):
        raise ValueError("Invalid parent, model or dependency hash")
    if value not in rule.get("values", [None]):
        raise ValueError("Unregistered ablation setting")
    if protocol["budgets"] != list(BUDGETS) or protocol["views"] != list(VIEWS):
        raise ValueError("Ablation panel differs from frozen protocol")
    if matched is not None:
        if (code not in ("F1", "B6", "X4", "X6a")
                or not re.fullmatch("[a-f0-9]{64}", matched)):
            raise ValueError("Only matching verified checkpoints may be reused")
    execution = rule["execution"]
    if execution == "reuse_or_train":
        execution = "reuse" if matched else "retrain"
    config = dict(parent, ablation=code)
    if value is not None:
        config[rule["module"]] = value
    views = {"B6": ["full", "no_physical"], "G9": ["no_physical", "no_load", "native"],
             "X4": list(VIEWS), "X6a": list(VIEWS), "X6b": list(VIEWS)}.get(code, ["full"])
    digest = sha256(json.dumps(parent, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(**{**rule, "execution": execution}, model=model, config=config,
                checkpoint_sha256=checkpoint, parent_sha256=digest, reuse_sha256=matched,
                retrain=execution in ("retrain", "fit_head", "fit_kernel"),
                seeds=protocol["formal_seeds"], budgets=protocol["budgets"], views=views,
                panel="V2" if code in ("G9", "B6", "X4") else
                      "V1+V2+V4" if code in ("X6a", "X6b") else "V1",
                anchors=list(range(5)) if code in ("X4", "X6a", "X6b") else [],
                mode="X6b" if code == "X6b" else "X6a",
                independent=code in ("F3", "F4"))


def x1_targets(retained):
    """B plus the fastest retained neural candidate, ties by config hash then epoch."""
    fastest = min(retained, key=lambda r: (r["latency"], r["config_sha256"], r["epoch"]))
    return sorted({"B", fastest["model"]})


def triggers(e3_minus_e, kl, loading, partial_mass):
    # 14 main coordinates followed by 13*14 budget cells. Lower errors are better.
    high = np.asarray(e3_minus_e["ci"])[1, 14:196].reshape(13, 14)[-4:, :4]
    recent = np.asarray([kl, loading])
    if recent.shape != (2, 3) or not np.isfinite(recent).all() or not np.isfinite(high).all():
        raise ValueError("Invalid conditional evidence")
    return {"E5": bool(np.any(high < 0)), "F7": bool(np.all(recent < .001)),
            "G11": bool(partial_mass)}


class IndependentField(ConditionalField):
    """X2 or X3, full six-axis marginal per point, zero cross-point blocks."""

    def __init__(self, parent, mean, marginal):
        self.kernel = parent.kernel
        self.coordinates = parent.coordinates
        self.normalized_mean = mean / self.kernel.scale
        self.blocks = marginal
        np.linalg.cholesky(marginal)

    @property
    def marginal(self):
        return self.blocks

    def _normalized_covariance(self, indices):
        blocks = self.blocks[indices] / np.outer(self.kernel.scale, self.kernel.scale)
        return block_diag(*blocks)

    def covariance_pairs(self, pairs):
        i, j = pairs.T
        return self.blocks[i] * (i == j)[:, None, None]


def field_control(code, pair, request, head=None):
    """Keep system centers and query mapping identical, including F's separate factor."""
    if code not in ("X2", "X3", "F8"):
        raise ValueError("Expected a field replay control")
    if code == "X3":
        means, variances = head.predict(request)
    result = []
    for repeat, prediction in enumerate(pair[:2]):
        field = prediction.field
        if code == "F8":
            n = len(field.mean)
            replay = ConditionalField(field.kernel, field.coordinates, np.zeros((n, 6)),
                                      np.empty((0, n, 6)))
        elif code == "X2":
            replay = IndependentField(field, field.mean, field.marginal)
        else:
            replay = IndependentField(field, means[repeat], variances[repeat, :, :, None] * np.eye(6))
        result.append(replace(prediction, field=replay))
    return (*result, *pair[2:])


def permutation_check(request, predict, *, seed=731, atol=1e-6, rtol=1e-5):
    """X5: align changed row order and distinct configuration numbering before comparison."""
    rng = np.random.default_rng(seed)
    support = rng.permutation(len(request.support))
    query = rng.permutation(len(request.query))
    config = rng.permutation(len(request.query_q))
    changed = replace(request, support=tuple(request.support[i] for i in support),
                      observations=tuple(request.observations[i] for i in support),
                      query=tuple(request.query[i] for i in query),
                      indices=np.argsort(config)[request.indices[query]], query_q=request.query_q[config])
    original, shuffled = predict(request), predict(changed)

    def check(before, after):
        np.testing.assert_allclose(before, after, atol=atol, rtol=rtol, equal_nan=False)

    for a, b in zip(original[:2], shuffled[:2], strict=True):
        for name in ("g_hat", "e_hat", "y_hat"):
            check(getattr(a, name)[query], getattr(b, name))
        check(a.field.mean[config], b.field.mean)
        check(a.field.marginal[config], b.field.marginal)
        for start in range(0, len(config), 16):
            rows = np.arange(start, min(start+16, len(config)))
            i, j = np.meshgrid(rows, np.arange(len(config)), indexing="ij")
            pairs = np.column_stack((i.ravel(), j.ravel()))
            check(a.field.covariance_pairs(config[pairs]), b.field.covariance_pairs(pairs))
    if len(original) == 3:
        check(original[2][query], shuffled[2])
    return original


def fit_ard(fields, kernel):
    """X7. Fit six lengths by three-repeat Train likelihood, holding amplitude and eta fixed."""
    samples = []
    repeat = np.eye(3) * (1 - kernel.eta) + kernel.eta
    root = np.linalg.cholesky(repeat)
    for q, r in fields:
        if q.shape != (len(q), 6) or r.shape != (len(q), 3, 6) or not np.isfinite(r).all():
            raise ValueError("Expected normalized Train commands and three unique repeats")
        white = np.linalg.solve(root, r / kernel.scale).reshape(len(q), 18)
        samples.append((q, white))
    if not samples:
        raise ValueError("No Train fields")

    def objective(log_length):
        total = 0.
        for q, r in samples:
            gram = matern32(squareform(pdist(q / np.exp(log_length))), 1.)
            gram.flat[::len(q)+1] += 1e-9
            factor = np.linalg.cholesky(gram)
            z = solve_triangular(factor, r, lower=True)
            total += (.5 * np.sum(z*z) + 18 * np.log(factor.diagonal()).sum()) / len(q)
        return total / len(samples)

    result = minimize(objective, np.full(6, np.log(kernel.length)), method="L-BFGS-B",
                      bounds=[(np.log(.005), np.log(50.))]*6)
    if not result.success:
        raise RuntimeError(result.message)
    return np.exp(result.x)


def ard_request(request, base, lengths):
    """Transform GP coordinates only, preserving command order and all neural features."""
    kernel, _ = kernel_for(base, request)
    lengths = np.asarray(lengths)
    if lengths.shape != (6,) or not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("Expected six positive lengths")
    ratio = kernel.length / lengths
    return replace(request, support=tuple(replace(row, q=row.q*ratio) for row in request.support),
                   query_q=request.query_q*ratio)


def replay(spec, request, model, stats, *, head=None, lengths=None, scheme="C"):
    """Model must be built from spec['config']; tables must match the changed centers."""
    code = spec["id"]
    if model.variant != code:
        raise ValueError("Center was not built with the requested variant")
    if spec["execution"] == "stratify":
        raise ValueError("Use archived per-view panels for stratification")

    def predict(public):
        support, query = centers(public, model.centers, spec["mode"])
        conditioned = ard_request(public, model.base, lengths) if code == "X7" else public
        posterior = condition(model.base, conditioned, support, query, stats, spec["mode"], scheme)
        pair = tuple(posterior.predict(task) for task in "AB")
        if model.kind == "F":
            pair += (model.system_factor(public),)
        if code in ("X2", "X3", "F8"):
            return field_control(code, pair, public, head)
        return pair

    if code == "X5":
        return permutation_check(request, predict)
    return predict(request)
