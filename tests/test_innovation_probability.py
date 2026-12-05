"""Independent dense reference, grouped leakage and streaming estimator tests."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal

from docs.geu_v5.geu_v5.physics import chart_exp
from src.model_competition.evaluation_scores import Panel
from src.models.ger_probability import Estimator, Stats, centers, condition, held_out_requests
from src.models.ger_probability.crossfit import command_groups, group_folds
from src.models.ger_v0.probability import Kernel
from src.models.ger_v0.public import BUDGETS, Observation, Request, Robot, Row


def fixture(n=12, seed=731):
    rng = np.random.default_rng(seed)
    scale = np.repeat([.4, .0004], 3)
    kernel = Kernel(.65, .28, scale)
    base = SimpleNamespace(visible_kernel=kernel, hidden_kernel=kernel, joint_scale=np.ones(6),
                           shared_error=scale**2 * .05, row_error=scale**2 * .1)
    inverse = np.arange(n) // 2
    q = rng.uniform(-1., 1., size=(inverse[-1]+1, 6))
    query_q = rng.uniform(-1., 1., size=(11, 6))
    nominal = chart_exp(rng.normal(size=(n, 6)) * np.repeat([500., .5], 3))
    # Keep angles inside the principal chart for the measured increments.
    r = rng.normal(size=q.shape)[inverse] * scale
    ge = rng.normal(size=(n, 12)) * np.tile(scale, 2)
    actual = chart_exp(ge[:, :6] + ge[:, 6:] + r) @ nominal
    rows = tuple(Row(q[j], t, None, None, None) for j, t in zip(inverse, nominal))
    observations = tuple(Observation(t[:3, 3], t[:3, :3]) for t in actual)
    indices = np.repeat(np.arange(len(query_q)), 2)
    query = tuple(Row(command, np.eye(4), None, None, None) for command in query_q[indices])
    request = Request("A", Robot.from_public({}), rows, observations, query, indices, query_q)
    return base, request, ge, r


def specification(base, n, mode, scheme):
    kernel = base.hidden_kernel
    feedback = np.array([[-.25, .5], [.1, -.4]])
    if mode == "X6b":
        feedback[:, 0] = 0.
    if scheme == "B":
        feedback[:] = 0.
    if scheme == "A":
        return None
    return Stats(mode, scheme, n, False, .03 * kernel.scale, feedback,
                 kernel.scale[::3, None]**2 * [[.2, .3, .1, .2], [.1, .15, .2, .08]])


def dense(base, request, center, stats, task):
    kernel = base.hidden_kernel
    unique, inverse, _ = command_groups(request)
    q = request.query_q
    k = kernel.spatial(unique, unique)
    p = k.copy()
    np.fill_diagonal(p, 0.)
    if stats and stats.mode == "X6b":
        folds = group_folds(unique)
        p[folds[:, None] == folds] = 0
    p /= p.sum(axis=1, keepdims=True)
    j = np.eye(len(unique))[inverse]
    delta = center[:, :6] + center[:, 6:]
    obs = [measurement.local_model(row.tcp, m)
           for row, measurement, m in zip(request.support, request.observations, delta)]
    h = block_diag(*[item[1] for item in obs])
    d = np.concatenate([item[0] for item in obs])
    if stats is None:
        feedback = np.zeros((6, 2))
        var = np.column_stack((np.zeros((6, 2)), base.shared_error, base.row_error))
    else:
        feedback = np.repeat(stats.feedback, 3, axis=0)
        var = np.repeat(stats.variance, 3, axis=0)
        d -= h @ np.tile(stats.bias, len(center))
    design = h @ (np.kron(j, np.diag(1 + feedback[:, 0])) + np.kron(j @ p, np.diag(feedback[:, 1])))
    axis = np.diag(kernel.scale**2)
    noise = (np.kron(np.ones((len(center), len(center))), np.diag(var[:, 0]))
             + np.kron(j @ k @ j.T, np.diag(var[:, 1])) + np.kron(j @ j.T, np.diag(var[:, 2]))
             + np.kron(np.eye(len(center)), np.diag(var[:, 3])))
    w = design @ np.kron(k, axis) @ design.T + h @ noise @ h.T
    cross = (.3 if task == "B" else 1.) * np.kron(kernel.spatial(q, unique), axis) @ design.T
    return cross @ np.linalg.solve(w, d), np.kron(kernel.spatial(q, q), axis) - cross @ np.linalg.solve(w, cross.T)


class InnovationTests(unittest.TestCase):
    def test_full_and_mixed_channels_against_dense_joint(self):
        base, full, ge, _ = fixture()
        partial = tuple(Observation(None if i % 3 == 1 else o.position,
                                    None if i % 3 == 0 else o.orientation)
                        for i, o in enumerate(full.observations))
        for request in (full, replace(full, observations=partial)):
            for mode in ("X6a", "X6b"):
                for scheme in ("A", "B", "C"):
                    stats = specification(base, 12, mode, scheme)
                    episode = condition(base, request, ge, np.zeros((22, 12)), stats, mode, scheme)
                    for task in ("A", "B"):
                        result = episode.predict(task)
                        field = result.field
                        mean, cov = dense(base, request, ge, stats, task)
                        assert_allclose(result.y_hat[::2], result.y_hat[1::2])
                        assert_allclose(field.mean.ravel(), mean, atol=2e-10)
                        assert_allclose(field.covariance(), cov, atol=2e-11)
                        assert_allclose(cov, cov.T, atol=1e-14)
                        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0)
                        assert_allclose(field.marginal[0], cov[:6, :6], atol=1e-11)
                        idx = np.r_[18:24, 0:6]
                        assert_allclose(field.covariance([3, 0]), cov[np.ix_(idx, idx)], atol=2e-11)
                        assert_allclose(field.covariance_pairs(np.array([[3, 0]]))[0],
                                        cov[18:24, :6], atol=2e-11)
                        point = np.zeros((11, 6))
                        self.assertAlmostEqual(field.logpdf(point), multivariate_normal.logpdf(
                            point.ravel(), mean=mean, cov=cov), places=6)

    def test_grouped_permutation_and_no_access_to_held_poses(self):
        _, request, _, _ = fixture()
        def predict(req):
            values = np.stack([o.position for o in req.observations])
            return np.tile(values.mean(0), (len(req.query), 4))
        a, query_a = centers(request, predict)
        b, query_b = centers(request, predict, "X6b")
        assert_allclose(query_a, query_b)
        self.assertFalse(np.allclose(a, b))
        splits = list(held_out_requests(request))
        self.assertEqual(len(splits), 5)
        self.assertEqual(len(list(held_out_requests(request, leave_one_out=True))), 6)
        for held, partial in splits:
            self.assertFalse(set(map(tuple, partial.query_q)) & {tuple(row.q) for row in partial.support})
            altered = list(request.observations)
            for i in held:
                altered[i] = Observation(np.full(3, 101.), np.eye(3))
            replay = replace(request, observations=tuple(altered))
            assert_allclose(centers(replay, predict, "X6b")[0][held], b[held])
        shuffled = replace(request, support=request.support[::-1], observations=request.observations[::-1])
        assert_allclose(centers(shuffled, predict, "X6b")[0][::-1], b)
        with self.assertRaises(ValueError):
            centers(replace(request, support=request.support[:2], observations=request.observations[:2]),
                    predict, "X6b")

    def test_fitting_signed_feedback_merge_and_scope(self):
        combined = Estimator()
        parts = [Estimator(), Estimator()]
        for seed in range(8):
            base, request, ge, r = fixture(32, seed)
            center = ge.copy()
            center[:, :6] -= -.42 * r + .2 * base.hidden_kernel.scale
            for estimator in (combined, parts[seed % 2]):
                estimator.add(base, request, center, ge, r)
        parts[0].merge(parts[1])
        stats = combined.fit()[32]
        assert_allclose(parts[0].fit()[32].feedback, stats.feedback, atol=1e-12)
        assert_allclose(stats.feedback[:, 0], -.42, atol=.002)
        assert_allclose(stats.bias / base.hidden_kernel.scale, .2, atol=.002)
        self.assertTrue((stats.variance[:, -1] > 0).all())
        self.assertEqual(Stats.from_dict(json.loads(json.dumps(stats.to_dict(), allow_nan=False))).to_dict(),
                         stats.to_dict())
        for mode, scheme in (("X6b", "C"), ("X6a", "B")):
            estimator = Estimator(mode, scheme)
            estimator.add(base, request, center, ge, r)
            fitted = estimator.fit()[32]
            assert_allclose(fitted.feedback[:, 0], 0)
            with self.assertRaises(ValueError):
                condition(base, request, center, np.zeros((22, 12)), fitted)
        r[1] += 1
        with self.assertRaises(ValueError):
            combined.add(base, request, center, ge, r)

    def test_all_budgets_and_joint_scores(self):
        estimator = Estimator()
        for budget in BUDGETS:
            base, request, ge, r = fixture(budget)
            estimator.add(base, request, ge, ge, r)
        stats = estimator.fit()
        self.assertEqual(tuple(stats), BUDGETS)
        conditioned = condition(base, request, ge, np.zeros((22, 12)), stats[512])
        field = conditioned.predict("A").field
        shuffled = replace(request, query=request.query[::-1], indices=10-request.indices[::-1],
                           query_q=request.query_q[::-1])
        other = condition(base, shuffled, ge, np.zeros((22, 12)), stats[512]).predict("A").field
        assert_allclose(field.mean, other.mean[::-1], atol=1e-11)
        assert_allclose(field.covariance(), other.covariance(np.arange(11)[::-1]), atol=1e-11)
        scale = base.hidden_kernel.scale
        panel = Panel(SimpleNamespace(coordinates=request.query_q), [.5, 1.], 731)
        oracle = SimpleNamespace(rho=.3, mean=np.zeros_like(field.mean),
                                 covariance=lambda i, j, c: np.zeros((len(i), 6)))
        scores, _, _ = panel.probability(field, field.mean, scale, oracle, 0)
        assert_allclose(scores["coverage"], 1.)
        assert_allclose(scores["joint_coverage"], 1.)
        self.assertTrue(np.all(np.diff(scores["width"], axis=0) > 0))
        self.assertTrue(np.isfinite(scores["joint"]).all())
        self.assertTrue((scores["joint"][1:] > 0).all())
        expected = [-field.logpdf(field.mean[ids], ids, units_scale=scale) / 48 for ids in panel.blocks]
        self.assertAlmostEqual(scores["joint"][0], np.mean(expected))
