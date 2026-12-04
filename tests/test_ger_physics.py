import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag

from docs.geu_v5.geu_v5.physics import chain_frames, chart_log
from src.models.ger_joint.model import JointModel
from src.models.ger_joint.posterior import Posterior
from src.models.ger_physics.model import PhysicsModel, fit
from src.models.ger_physics.response import basis
from src.models.ger_v0.data import visible
from src.models.ger_v0.probability import Kernel
from src.models.ger_v0.train import Settings, fit as fit_v0
from tests.test_ger_v0 import Fixture


class ResponseTests(unittest.TestCase):
    def test_dense_gaussian(self):
        rng = np.random.default_rng(92)
        kernel = Kernel(.8, .3, np.linspace(.4, .9, 6))
        shared = np.linspace(.001, .006, 6)
        row = np.linspace(.01, .06, 6)
        q = np.array([[.2], [.6], [.2], [.1]])
        query = np.array([[.3], [.9]])
        design = rng.normal(size=(4, 6, 5))
        chol = np.diag(np.arange(1., 6.) / 5)
        mean = rng.normal(size=5)
        for hs in ([np.eye(6)]*4, [np.eye(6), rng.normal(size=(3, 6)), np.eye(6)[3:], np.eye(6)]):
            observed = [(rng.normal(size=len(h)), h) for h in hs]
            post = Posterior(kernel, q, observed, design, mean, chol, shared, row, query)
            h = block_diag(*hs)
            d = np.concatenate([v for v, _ in observed])
            a = h @ design.reshape(-1, 5)
            prior = chol @ chol.T
            sigma = np.diag(kernel.scale**2)
            noise = np.kron(np.eye(4), np.diag(row)) + np.kron(q == q.T, np.diag(shared))
            v = h @ (np.kron(kernel.spatial(q, q), sigma) + noise) @ h.T + a @ prior @ a.T
            assert_allclose(post.mean, mean + prior @ a.T @ np.linalg.solve(v, d), atol=1e-10)
            for task, factor in (("A", 1.), ("B", kernel.eta)):
                cross = factor * np.kron(kernel.spatial(query, q), sigma) @ h.T
                field = post.field(task, True)
                expected = np.kron(kernel.spatial(query, query), sigma) - cross @ np.linalg.solve(v, cross.T)
                assert_allclose(field.mean.ravel(), cross @ np.linalg.solve(v, d), atol=1e-10)
                assert_allclose(field.covariance(), expected, atol=1e-10)
                assert_allclose(field.marginal[1], expected[6:, 6:], atol=1e-10)
                assert_allclose(field.covariance_pairs(np.array([[1, 0]]))[0], expected[6:, :6], atol=1e-10)
                z_r = -post.z_root @ (field.correction * kernel.scale).reshape(5, -1)
                assert_allclose(z_r, -prior @ a.T @ np.linalg.solve(v, cross.T), atol=1e-10)
                plugin = post.field(task, False)
                assert_allclose(plugin.mean, field.mean)
                self.assertGreater(np.trace(expected - plugin.covariance()), 0.)

    def test_fit_fast_public_and_masks(self):
        dataset = Fixture()
        pre = np.tile(np.eye(4), (6, 1, 1))
        pre[:, 0, 3] = .12
        axes = np.eye(3)[[2, 1, 1, 0, 1, 0]]
        post = np.tile(np.eye(4), (6, 1, 1))
        for grid, _, _ in dataset.samples:
            grid.robot.update(nominal_chain=visible(None), link_com_body_m=visible(np.zeros((6, 3))))
            grid.robot["nominal_chain"] = {"mask": True, "value": {
                "joint_pre_m": pre.tolist(), "joint_post_m": post.tolist(),
                "joint_axis_local": axes.tolist(), "link6_to_flange_m": np.eye(4).tolist()}}
        response = basis(grid.robot, grid.q, np.ones(len(grid.q)), np.zeros((len(grid.q), 3)))
        bodies, _, _ = chain_frames(grid.q, pre, axes, post)
        shifted = post.copy()
        shifted[2, 1, 3] = 1e-7 * .12
        moved, _, _ = chain_frames(grid.q, pre, axes, shifted)
        numeric = chart_log(moved[:, -1] @ np.linalg.inv(bodies[:, -1])) / 1e-4
        assert_allclose(response[:, :, 19], numeric, atol=1e-8)
        settings = Settings(ridge_alphas=(.005,), gp_installations=5, gp_configurations=16)
        models, scales, _, _ = fit_v0(dataset, settings)
        baseline = models[.005]
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/model_competition/C.json").read_text())
        with patch("src.models.ger_physics.train.train_episodes",
                   lambda data, record: data.episodes(record, data.grid(record))), patch(
                       "src.models.ger_physics.train.BUDGETS", (8, 12)):
            model, report = fit(dataset, baseline, scales, config)
        self.assertEqual(report["train_installations"], 5)
        record = dataset.records("Validation")[0]
        grid = dataset.grid(record)
        episode = dataset.episodes(record, grid)[0]
        for candidate, cls in ((model, PhysicsModel), (model.joint(), JointModel)):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.npz"
                candidate.save(path)
                candidate = cls.load(path, baseline)
            for view in ("full", "no_orientation", "native", "no_load", "no_physical"):
                fast = candidate.prepare(grid, view).condition(episode, 8)
                public = candidate.condition(episode.request(8, "A", view))
                assert_allclose(fast.system, public.system, atol=1e-8)
                for task in ("A", "B"):
                    prediction = fast.predict(task)
                    field = public.predict(task).field
                    assert_allclose(prediction.field.mean, field.mean, atol=1e-8)
                    assert_allclose(prediction.field.covariance(), field.covariance(), atol=1e-8)
                    if cls is JointModel and view == "full":
                        blocks = fast.uncertainty(task, [0, 1, 2])
                        self.assertGreater(np.linalg.eigvalsh(blocks["y_cov"]).min(), -1e-9)
                        self.assertGreater(np.linalg.norm(blocks["ge_r_cross"]), 0.)
