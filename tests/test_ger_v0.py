import copy
from dataclasses import dataclass
import json
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal

from docs.geu_v5.geu_v5.physics import chart_exp
from src.models.ger_v0.data import BUDGETS, Episode, Grid, Production, REPORT, visible
from src.models.ger_v0.model import Model, features
from src.models.ger_v0.probability import ConditionedSupport, Kernel, fit_kernel
from src.models.ger_v0.public import Observation, Request, Robot, Row
from src.models.ger_v0.train import Settings, fit, run


def example(seed):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-2., 2., size=(20, 6))
    q[:, 0] = np.linspace(-2.5, 2.5, 20)
    nominal = np.tile(np.eye(4), (20, 2, 1, 1))
    nominal[..., 0, 3] = .6 + .1*np.cos(q[:, 0, None])
    nominal[..., 1, 3] = .1*np.sin(q[:, 0, None])
    kernel = Kernel(.38, .46, np.array([.21]*3 + [2e-4]*3))
    covariance = np.kron(kernel.spatial(q/6, q/6), np.full((3, 3), kernel.eta) +
                         np.eye(3)*(1-kernel.eta))
    r = (np.linalg.cholesky(covariance) @ rng.normal(size=(60, 6))).reshape(20, 3, 6) * kernel.scale
    h = np.sin(q[:, 0, None, None]) + 0.2*np.cos(q[:, 1, None, None])
    g = np.broadcast_to(h * np.array([.1, -.3, .4, 1e-4, 2e-4, -1e-4]), (20, 2, 6)).copy()
    e = np.broadcast_to(h * np.array([.5, .1, .2, 2e-4, -1e-4, 3e-4]), (20, 2, 6)).copy()
    e[:, 1] *= 2
    g += rng.normal(size=(1, 1, 6))*kernel.scale*.2
    y = (g+e)[:, :, None] + r[:, None]
    actual = chart_exp(y) @ nominal[:, :, None]
    robot = {"joint_limits_rad": visible(np.tile([-3., 3.], (6, 1))),
             "link_mass_kg": visible([1., 2., 3., 4., 5., 6.]),
             "payload_rating_kg": visible(4.)}
    grid = Grid(q, nominal, np.array([0., 1.]), np.array([[0., 0., .05], [0., 0., .05]]), robot, actual)
    tables = {"budgets": np.array(BUDGETS)}
    for fold in (0, 1):
        supply = range(fold*10, (fold+1)*10)
        queries = range((1-fold)*10, (2-fold)*10)
        tables[f"fold{fold}_R1_support"] = np.array([(i, l, 0) for i in supply for l in range(2)])
        tables[f"fold{fold}_R1_query"] = np.array([(i, l, 0) for i in queries for l in range(2)])
        tables[f"fold{fold}_R2_query"] = np.array([(i, l, k) for i in queries for l in range(2) for k in range(2)])
    return grid, {"G": g, "E": e, "R": r, "total": y}, tables


@dataclass(frozen=True)
class FixtureRecord:
    index: int
    role: str
    model: str


class Fixture:
    def __init__(self):
        self.samples = [example(i) for i in range(7)]
        self.calls = []

    def records(self, role):
        indices = range(5) if role == "Train" else range(5, 7)
        return [FixtureRecord(i, role, f"model-{i % 2}") for i in indices]

    def grid(self, record, *, observations=False):
        return self.samples[record.index][0]

    def train_labels(self, record):
        if record.role != "Train":
            raise AssertionError("Training called on non-Train")
        self.calls.append("fit")
        labels = self.samples[record.index][1]
        return np.concatenate((labels["G"], labels["E"]), axis=-1), labels["R"]

    def episodes(self, record, grid):
        return tuple(Episode(grid, self.samples[record.index][2], fold) for fold in (0, 1))

    def validation_labels(self, record):
        if record.role != "Validation":
            raise AssertionError("Scoring called outside Validation")
        self.calls.append("score")
        return self.samples[record.index][1]


class ProbabilityTests(unittest.TestCase):
    def test_dense_reference_with_shared_loads_partial_rows_and_cross_repeat(self):
        kernel = Kernel(.7, .37, np.linspace(.4, .9, 6))
        q = np.array([[.1, .2], [.4, .3], [.1, .2], [.7, .3]])
        p = np.array([[.2, .5], [.6, .7], [.9, .5]])
        shared = np.linspace(.003, .008, 6)
        independent = np.linspace(.01, .02, 6)
        rng = np.random.default_rng(47)
        h = [np.eye(6), rng.normal(size=(3, 6)), np.eye(6)[3:], np.eye(6)]
        y = [rng.normal(size=len(item)) for item in h]
        support = ConditionedSupport(kernel, q, zip(y, h, strict=True), shared, independent)
        h_matrix = block_diag(*h)
        distinct = np.all(q[:, None] == q[None, :], axis=2)
        prior = np.kron(kernel.spatial(q, q), np.diag(kernel.scale**2))
        nuisance = np.kron(distinct, np.diag(shared)) + np.kron(np.eye(len(q)), np.diag(independent))
        v = h_matrix @ (prior + nuisance) @ h_matrix.T
        prior_p = np.kron(kernel.spatial(p, p), np.diag(kernel.scale**2))
        results = {}
        for task, coefficient in (("A", 1.), ("B", kernel.eta)):
            cross = coefficient * np.kron(kernel.spatial(p, q), np.diag(kernel.scale**2)) @ h_matrix.T
            expected_mean = cross @ np.linalg.solve(v, np.concatenate(y))
            expected_cov = prior_p - cross @ np.linalg.solve(v, cross.T)
            prediction = support.predict(p, task)
            results[task] = prediction
            assert_allclose(prediction.mean.ravel(), expected_mean, atol=1e-12)
            assert_allclose(prediction.covariance(), expected_cov, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(prediction.covariance()).min(), 0)
            assert_allclose(prediction.covariance(), prediction.covariance().T, atol=1e-14)
            for i, marginal in enumerate(prediction.marginal):
                assert_allclose(marginal, expected_cov[6*i:6*i+6, 6*i:6*i+6], atol=1e-12)
            assert_allclose(prediction.covariance_pairs(np.array([[1, 0]]))[0],
                            expected_cov[6:12, :6], atol=1e-12)
            order = np.r_[12:18, 0:6]
            assert_allclose(prediction.covariance([2, 0]), expected_cov[np.ix_(order, order)], atol=1e-12)
            r = rng.normal(size=(3, 6))
            self.assertAlmostEqual(prediction.logpdf(r), multivariate_normal.logpdf(
                r.ravel(), mean=expected_mean, cov=expected_cov), places=10)
        assert_allclose(results["B"].mean, kernel.eta * results["A"].mean)
        assert_allclose(prior_p - results["B"].covariance(),
                        kernel.eta**2 * (prior_p - results["A"].covariance()), atol=1e-12)

    def test_profile_recovers_distinct_kernel_and_output_units(self):
        fields = [(grid.q/6, truth["R"]) for grid, truth, _ in (example(seed) for seed in range(24))]
        trained, info = fit_kernel(fields)
        self.assertTrue(info["converged"], info)
        self.assertAlmostEqual(trained.eta, .46, delta=.1)
        self.assertAlmostEqual(trained.length, .38, delta=.12)
        assert_allclose(trained.scale, [.21]*3 + [2e-4]*3, rtol=.3)

    def test_position_jacobian_matches_true_tcp_mapping(self):
        nominal = np.eye(4)
        nominal[:3, 3] = [.9, .3, -.2]
        mean = np.array([2., 1., 3., .001, -.002, .003])
        step = np.array([.02, -.04, .03, 2e-5, -1e-5, 3e-5])
        measured = (chart_exp(mean + step) @ nominal)[:3, 3]
        innovation, jacobian = Observation(measured, None).local_model(nominal, mean)
        assert_allclose(jacobian @ step, innovation, atol=1e-6)
        self.assertGreater(np.max(np.abs(innovation - step[:3])), .01)


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = Fixture()
        cls.settings = Settings(ridge_alphas=(.005, .05), gp_installations=5,
                                gp_configurations=16, validation_views=("full", "no_orientation"),
                                validation_budgets=(8, 12))
        cls.candidates, _, _, _ = fit(cls.fixture, cls.settings)
        cls.model = cls.candidates[.005]
        record = cls.fixture.records("Validation")[0]
        cls.episode = cls.fixture.episodes(record, cls.fixture.grid(record))[0]

    def test_closure_broadcast_ab_and_reordering(self):
        a, b = (self.episode.request(8, task, "full") for task in ("A", "B"))
        self.assertEqual(a["support"], b["support"])
        pa, pb = (self.model.predict(request) for request in (a, b))
        assert_allclose(pa.g_hat, pb.g_hat)
        assert_allclose(pa.e_hat, pb.e_hat)
        assert_allclose(pb.field.mean, self.model.visible_kernel.eta * pa.field.mean)
        for prediction in (pa, pb):
            remainder = prediction.y_hat - prediction.g_hat - prediction.e_hat
            assert_allclose(remainder, prediction.field.mean[prediction.indices])
            assert_allclose(remainder[::2], remainder[1::2])

        perm = np.random.default_rng(2).permutation(len(a["query"]))
        reordered = copy.deepcopy(a)
        reordered["support"].reverse()
        reordered["query"] = [reordered["query"][i] for i in perm]
        shuffled = self.model.predict(reordered)
        assert_allclose(shuffled.y_hat, pa.y_hat[perm], atol=1e-12)
        assert_allclose(shuffled.field.covariance(), pa.field.covariance(), atol=1e-13)
        config_order = np.arange(len(pa.field.mean))[::-1]
        for row in reordered["query"]:
            row["config_index"] = int(config_order[row["config_index"]])
        reindexed = self.model.predict(reordered)
        assert_allclose(reindexed.y_hat, shuffled.y_hat, atol=1e-12)
        assert_allclose(reindexed.field.covariance(), pa.field.covariance(config_order), atol=1e-13)

    def test_masks_and_input_leakage(self):
        request = self.episode.request(8, "A", "no_orientation")
        position_only = self.model.predict(request)
        self.assertTrue(np.isfinite(position_only.y_hat).all())
        orientation_only = self.episode.request(8, "A", "full")
        for row in orientation_only["support"]:
            row["obs_tcp_position_m"] = visible(None)
        self.assertTrue(np.isfinite(self.model.predict(orientation_only).y_hat).all())
        native = self.model.condition(self.episode.request(8, "A", "native"))
        self.assertIs(native.support.kernel, self.model.hidden_kernel)
        for view in ("no_physical", "no_load", "native"):
            robot = self.episode.grid.robot_view(view)
            row = self.episode.grid.public_row(3, 1, view, 0)
            assert_allclose(features([Row.from_public(row)], Robot.from_public(robot))[0],
                            self.episode.grid.feature_rows(view)[7], equal_nan=True)
        for section, key in (("support", "G"), ("support", "truth"), ("query", "obs_tcp_position_m"),
                             ("query", "R"), ("robot_nominal", "true_stiffness")):
            bad = copy.deepcopy(request)
            target = bad[section][0] if isinstance(bad[section], list) else bad[section]
            target[key] = None
            with self.assertRaises(ValueError):
                self.model.predict(bad)
        bad = copy.deepcopy(request)
        bad["support"][0]["q_cmd_rad"] = bad["query"][0]["q_cmd_rad"]
        with self.assertRaises(ValueError):
            Request.parse(bad)
        bad = copy.deepcopy(request)
        bad["support"][0]["episode_sweep"] = 1
        with self.assertRaises(ValueError):
            Request.parse(bad)
        no_labels = copy.deepcopy(self.episode)
        no_labels.grid.actual[no_labels.configs] = np.nan
        self.assertEqual(request, no_labels.request(8, "A", "no_orientation"))

    def test_synthetic_fit_selection_persistence_and_response(self):
        fixture = Fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            chosen = run(fixture, self.settings, output, provenance={"synthetic": True})
            self.assertIn(chosen, self.settings.ridge_alphas)
            self.assertNotIn("fit", fixture.calls[fixture.calls.index("score"):])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["validation"]["validation_installations"], 2)
            self.assertEqual(summary["train"]["train_installations"], 5)
            original = self.candidates[chosen]
            loaded = Model.load(output / "model.npz")
            request = self.episode.request(8, "B", "native")
            assert_allclose(original.predict(request).y_hat, loaded.predict(request).y_hat)
            public_file = Path(tmp) / "request.json"
            public_file.write_text(json.dumps(request), encoding="utf-8")
            response = Path(tmp) / "response.json"
            subprocess.run([sys.executable, "-B", "-m", "src.models.ger_v0.predict",
                            "--model", str(output / "model.npz"), "--request", str(public_file),
                            "--output", str(response)], check=True, capture_output=True)
            result = json.loads(response.read_text(encoding="utf-8"))
            self.assertEqual(result["r_distribution"]["family"], "gaussian")
            self.assertEqual(np.shape(result["r_cov_joint"]), (60, 60))
            assert_allclose(result["y_hat"], original.predict(request).y_hat)

    def test_frozen_npz_index_layout_at_every_budget(self):
        rng = np.random.default_rng(39)
        q = rng.uniform(-2.5, 2.5, (400, 6))
        q[:200, 0] = -1.5
        q[200:, 0] = 1.5
        nominal = np.tile(np.eye(4), (400, 6, 1, 1))
        actual = np.tile(nominal[:, :, None], (1, 1, 3, 1, 1))
        loads = np.array([0., .4, 1., 2., 1., 1.])
        robot = {"joint_limits_rad": visible(np.tile([-3., 3.], (6, 1)))}
        grid = Grid(q, nominal, loads, np.zeros((6, 3)), robot, actual)
        tables = {"budgets": np.array(BUDGETS)}
        for fold in (0, 1):
            support_side = range(fold*200, (fold+1)*200)
            query_side = range((1-fold)*200, (2-fold)*200)
            tables[f"fold{fold}_R1_support"] = np.array(
                [(i, load, 0) for i in support_side for load in range(6)][:512], dtype=np.int16)
            tables[f"fold{fold}_R1_query"] = np.array(
                [(i, load, 0) for i in query_side for load in range(6)], dtype=np.int16)
            tables[f"fold{fold}_R2_query"] = np.array(
                [(i, load, k) for i in query_side for load in range(6) for k in range(2)], dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.npz"
            np.savez_compressed(path, **tables)
            with np.load(path, allow_pickle=False) as source:
                episode = Episode(grid, source, 0)
            for budget in BUDGETS:
                parsed = self.model.predict(episode.request(budget, "B", "no_load"))
                self.assertEqual(parsed.y_hat.shape, (1200, 6))
                self.assertEqual(parsed.field.marginal.shape, (200, 6, 6))
            tables["fold0_R2_query"] = tables["fold0_R2_query"][:-1]
            with self.assertRaises(ValueError):
                Episode(grid, tables, 0)

    def test_read_only_production_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copyfile(REPORT / "generation_fingerprint_manifest.json", tmp / "generation_fingerprint.json")
            dataset = Production(tmp)
            self.assertEqual(len(dataset.records("Train")), 7419)
            self.assertEqual(len(dataset.records("Validation")), 2120)
            self.assertEqual(len(dataset.assets), 65)
            for asset in dataset.assets.values():
                Robot.from_public(asset)
            with self.assertRaises(ValueError):
                dataset.train_labels(dataset.records("Validation")[0])
            with self.assertRaises(KeyError):
                dataset.records("Test")


if __name__ == "__main__":
    unittest.main()
