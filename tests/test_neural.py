"""Synthetic public-interface and optimizer checks, with no production shard access."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import torch

from docs.geu_v5.geu_v5.physics import chain_frames, chart_exp
from src.model_competition.graph_inputs import prepare_graph, load_graph
from src.model_competition.panels import FitScope
from src.models.ger_neural import NeuralCenter, PointHead, fit_graph_stats
from src.models.ger_neural.attention import SetAttention
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_set.model import SetModel
from src.models.ger_v0.data import Episode, Grid, VIEWS, visible
from src.models.ger_v0.model import FeatureScale, Model
from src.models.ger_v0.probability import Kernel
from src.models.ger_v0.public import Request, BUDGETS


def fixture(single=False):
    rng = np.random.default_rng(42)
    count = 264
    q = rng.uniform(-2., 2., (count, 6))
    q[:256, 0] = rng.uniform(-2., -1., 256)
    q[256:, 0] = rng.uniform(1., 2., 8)
    pre = np.tile(np.eye(4), (6, 1, 1))
    post = pre.copy()
    flange = np.eye(4)
    if single:
        flange[0, 3] = 1.
    else:
        pre[:, :3, 3] = rng.normal(0., .12, (6, 3))
        post[:, :3, 3] = rng.normal(0., .05, (6, 3))
        flange[2, 3] = .03
    axes = np.eye(3)[[1, 2, 0, 1, 2, 0]]
    spec = dict(joint_pre_m=pre, joint_post_m=post, joint_axis_local=axes, link6_to_flange_m=flange)
    robot = {"nominal_chain": {"mask": True, "value": spec},
             "joint_limits_rad": visible(np.tile([-3., 3.], (6, 1))),
             "link_mass_kg": visible(np.arange(1., 7.)),
             "link_com_body_m": visible(np.zeros((6, 3))), "payload_rating_kg": visible(4.)}
    nominal = (chain_frames(q, pre, axes, post)[0][:, -1] @ flange).repeat(2, 0).reshape(-1, 2, 4, 4)
    scale = np.array([1.]*3 + [.001]*3)
    actual = chart_exp(rng.normal(size=(count, 2, 3, 6))*scale) @ nominal[:, :, None]
    grid = Grid(q, nominal, np.array([0., 3.]), np.array([[0., 0., .05], [.1, 0., .05]]), robot, actual)
    support = np.array([(i, l, 0) for i in range(256) for l in range(2)])
    query = np.array([(i, l, 0) for i in range(256, count) for l in range(2)])
    second = query.copy()
    second[:, 2] = 1
    episode = Episode(grid, dict(budgets=BUDGETS, fold0_R1_support=support, fold0_R1_query=query,
                                 fold0_R2_query=second, fold1_R1_query=support), 0)
    kernel = Kernel(.4, .3, scale)
    base = Model(FeatureScale(np.zeros(290), np.ones(290)), np.zeros((291, 12)), np.ones(6),
                 kernel, kernel, .01*scale**2, .03*scale**2)
    physics = PhysicsModel(base, np.zeros(48), np.eye(48), base.shared_error, base.row_error, np.eye(12))
    return episode, base, physics, {s: scale for s in "GERY"}


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cls.episode, cls.base, cls.physics, cls.scales = fixture()
        cls.stats = fit_graph_stats([cls.episode.grid])
        cls.fallback = NeuralCenter("B", cls.base, cls.scales, {}).eval()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def model(self, kind, **config):
        return NeuralCenter(kind, self.base, self.scales, dict(graph_stats=self.stats, **config),
                            self.physics, self.fallback)

    def request(self, n=8, view="full"):
        return Request.parse(self.episode.request(n, "A", view))

    def test_legacy_b_equivalence(self):
        model = self.model("B").eval()
        request = self.request()
        legacy = SetModel(self.base, model.set, model.ge_scale, model.y_scale)
        # Our fused row encoder changes FP32 GEMM batch dimensions.
        assert_allclose(model.centers(request)[1], legacy.condition(request).system, rtol=0, atol=1e-7)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 95820)

    def test_public_grid_equivalence_permutation_and_views(self):
        for kind in "BEFG":
            model = self.model(kind).eval()
            for view in VIEWS:
                request = self.request(view=view)
                s, q = model.centers(request)
                expected = model.centers_fold(self.episode, self.episode.support[:8], view)
                shuffled = replace(request, support=request.support[::-1],
                                   observations=request.observations[::-1], query=request.query[::-1],
                                   indices=request.indices[::-1])
                for x, y, z in zip((s, q), expected, model.centers(shuffled), strict=True):
                    assert_allclose(x, y, atol=3e-6)
                    assert_allclose(x, z[::-1], atol=3e-6)
                if kind == "G" and view not in ("full", "no_orientation"):
                    np.testing.assert_array_equal(q, self.fallback.centers(request)[1])

    def test_budget_stress_and_backward(self):
        for kind in "BEFG":
            model = self.model(kind)
            target = np.zeros((len(self.episode.query), 12))
            result = model.loss_fold(self.episode, self.episode.support, "full", target, 1)
            result["loss"].backward()
            self.assertTrue(torch.isfinite(torch.stack(list(result.values()))).all())
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0.)
            model.eval()
            prefixes = model.prefix_centers(self.episode, self.episode.support, "full", with_factor=True)
            for budget in BUDGETS:
                support, query = model.centers_fold(self.episode, self.episode.support[:budget], "full")
                self.assertEqual(support.shape, (budget, 12))
                self.assertTrue(np.isfinite(query).all())
                assert_allclose(prefixes[budget][0], support, atol=3e-6)
                assert_allclose(prefixes[budget][1], query, atol=3e-6)
                self.assertEqual(prefixes[budget][2] is not None, kind == "F")

    def test_attention_masks_chunking_and_batches(self):
        model = SetAttention(96, {"query_chunk": 13}).eval()
        x, obs, q = torch.randn(2, 512, 96), torch.randn(2, 512, 8), torch.randn(2, 31, 96)
        pad = torch.zeros(2, 512, dtype=torch.bool)
        pad[0, 12:] = True
        x[pad] = torch.nan
        obs[pad] = torch.nan
        batch, _ = model(x, obs, q, pad)
        self.assertTrue(torch.isfinite(batch).all())
        model.chunk = 64
        for i, n in enumerate((12, 512)):
            single = model(x[i:i+1, :n], obs[i:i+1, :n], q[i:i+1])[0]
            torch.testing.assert_close(batch[i:i+1], single, atol=1e-6, rtol=1e-5)
        with self.assertRaises(ValueError):
            model(x, obs, q, torch.ones_like(pad))

    def test_train_scoped_physics_prerequisite(self):
        # Reuse the production response fitter with synthetic legal Train episodes.
        grid = self.episode.grid
        records = [SimpleNamespace(directory=str(i), role="Train") for i in range(3)]
        rng = np.random.default_rng(314)
        labels = {r.directory: rng.normal(size=(*grid.nominal.shape[:2], 12)) *
                  np.tile(self.scales["G"], 2) for r in records}
        source = SimpleNamespace(grid=lambda row: grid,
                                 train_labels=lambda row: (labels[row.directory], np.zeros((len(grid.q), 3, 6))))
        scope = FitScope(source, records)
        with TemporaryDirectory() as temp, patch("src.models.ger_physics.train.train_episodes",
                                                return_value=(self.episode,)):
            path = Path(temp)
            report = prepare_graph(scope, self.base, self.scales, path)
            self.assertEqual(report["fit"]["train_installations"], 3)
            physics, stats = load_graph(path, self.base)
            self.assertTrue(np.isfinite(stats["nodes"]).all())
            self.assertTrue(np.isfinite(physics.mixing).all())
            with self.assertRaises(FileExistsError):
                prepare_graph(scope, self.base, self.scales, path)
            with self.assertRaises(ValueError):
                load_graph(path, replace(self.base, joint_scale=self.base.joint_scale*2))

    def test_f_prior_isolation_and_global_latent(self):
        model = self.model("F").eval()
        request = self.request()
        center = model.centers(request)[1]
        covariance = model.system_covariance(request, [0, 2])
        self.assertGreater(np.linalg.norm(covariance[:12, 12:]), 0.)
        self.assertGreater(np.linalg.eigvalsh(covariance).min(), -1e-10)
        model.loss(request, np.ones_like(center), 2)
        with torch.no_grad():
            for param in model.attention.recognition.parameters():
                param.fill_(float("nan"))
        np.testing.assert_array_equal(center, model.centers(request)[1])
        independent = self.model("F", ablation="F3").eval()
        independent.load_state_dict(model.state_dict())
        independent_cov = independent.system_covariance(request, [0, 2])
        assert_allclose(covariance[:12, :12], independent_cov[:12, :12])
        np.testing.assert_array_equal(independent_cov[:12, 12:], 0.)

    def test_variational_expected_reconstruction(self):
        attention = self.model("F").attention
        hidden = torch.randn(1, 4, 96)
        context = torch.randn(1, 1, 96)
        labels = torch.randn(1, 4, 12)
        center = attention.center(hidden)
        predicted, info = attention.latent_prediction(hidden, center, None, context, labels)
        recognized = attention.recognition(torch.cat((hidden, labels), -1)).mean(1, keepdim=True)
        mean, logvar = attention.posterior(torch.cat((recognized, context), -1)).chunk(2, -1)
        load = attention.loading(hidden).reshape(4, 12, 16)
        with torch.no_grad():
            z = mean + torch.randn(32768, 1, 16) * (.5*logvar.clamp(-10, 6)).exp()
            samples = center + torch.einsum("szk,qak->sqa", z, load)
            empirical = (samples-labels).square().mean()
            expected = (predicted-labels).square().mean() + info["trace"]
            torch.testing.assert_close(empirical, expected, atol=0., rtol=.02)

    def test_held_group_measurement_isolation(self):
        from src.models.ger_probability import centers
        for kind in "BEFG":
            model = self.model(kind).eval()
            for view in ("full", "native", "no_orientation"):
                request = self.request(12, view)
                first = centers(request, model.centers, "X6b")[0]
                for measurement in request.observations[:2]:
                    measurement.position[:] += .1
                second = centers(request, model.centers, "X6b")[0]
                np.testing.assert_array_equal(first[:2], second[:2])

    def test_updates_reduce_supervised_loss(self):
        request = self.request()
        target = np.tile(self.scales["G"], (len(request.query), 2)) * .3
        for kind in "BEFG":
            model = self.model(kind)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
            initial = model.loss(request, target, 1)["loss"].detach()
            for _ in range(12):
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(request, target, 1)["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                optimizer.step()
            self.assertLess(model.loss(request, target, 1)["loss"].item(), initial.item(), kind)

    def test_ablations(self):
        req = self.request()
        for kind, count in (("B", 8), ("E", 7), ("F", 8), ("G", 11)):
            for i in range(1, count+1):
                with self.subTest(model=kind, index=i):
                    model = self.model(kind, ablation=f"{kind}{i}")
                    result = model.loss(req, np.zeros((len(req.query), 12)), 2)
                    self.assertTrue(torch.isfinite(result["loss"]))
                    self.assertTrue(np.isfinite(model.eval().centers(req)[1]).all())
        self.model("B", ablation="B8", moment="local").centers(req)

    def test_total_only_and_independent_control(self):
        for view in ("full", "no_orientation"):
            req = self.request(view=view)
            for kind in "BEFG":
                model = self.model(kind, ablation="X1")
                loss = model.loss(req, np.zeros((2, len(req.query), 6)), 3)["loss"]
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in model.parameters()))
            head = PointHead(self.base, self.scales)
            mean, var = head.predict(req)
            self.assertEqual(mean.shape, (2, len(req.query_q), 6))
            self.assertTrue((var > 0).all())
            head.loss(req, np.zeros_like(mean)).backward()
