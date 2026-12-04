import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from numpy.testing import assert_allclose

from docs.geu_v5.geu_v5.physics import chart_exp
from src.model_competition.tasks import query_targets, train_episodes
from src.models.ger_set.model import SetModel, observed_rows, public_observations
from src.models.ger_set.train import fit
from src.models.ger_v0.data import Grid, ROOT, visible
from src.models.ger_v0.model import Model, FeatureMoments
from src.models.ger_v0.probability import Kernel
from src.models.ger_v0.public import Request, BUDGETS


class Synthetic:
    def __init__(self, path):
        self.path = path
        self.record = SimpleNamespace(directory="synthetic", role="Train")
        rng = np.random.default_rng(471)
        q = rng.uniform(-2, 2, (344, 6))
        nominal = np.tile(np.eye(4), (344, 6, 1, 1))
        nominal[..., 0, 3] = 1.2
        robot = {"joint_limits_rad": visible(np.tile([-3., 3.], (6, 1)))}
        self.grid_data = Grid(q, nominal, np.arange(6.), np.zeros((6, 3)), robot)
        self.ge = rng.normal(size=(344, 6, 12)) * np.tile([1., 1., 1., .001, .001, .001], 2)
        self.r = rng.normal(size=(344, 3, 6)) * np.array([.1, .1, .1, .0001, .0001, .0001])
        y = (self.ge[..., :6] + self.ge[..., 6:])[:, :, None] + self.r[:, None]
        np.savez(path / "observations.npz", pose_m=chart_exp(y) @ nominal[:, :, None])
        keys = np.array([(q, l, 0) for q in range(344) for l in range(6)], dtype=np.int16)
        halves = np.split(keys, 2)
        tables = {"budgets": BUDGETS}
        for fold in (0, 1):
            query = halves[1-fold]
            tables[f"fold{fold}_R1_support"] = halves[fold][:512]
            tables[f"fold{fold}_R1_query"] = query
            tables[f"fold{fold}_R2_query"] = np.vstack((query, query + [0, 0, 1]))
        np.savez(path / "episodes.npz", **tables)

    def _path(self, record, name):
        return self.path / name

    def records(self, role):
        return [self.record] if role == "Train" else []

    def grid(self, record):
        return self.grid_data

    def train_labels(self, record):
        return self.ge, self.r


class SetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        data = cls.data = Synthetic(folder)
        cls.episodes = train_episodes(data, data.record)
        moments = FeatureMoments()
        moments.add(data.grid_data.feature_rows("full"))
        scale = moments.freeze()
        kernel = Kernel(.3, .4, np.array([.1] * 3 + [.0001] * 3))
        base = Model(scale, np.zeros((len(scale.center)+1, 12)), np.ones(6), kernel, kernel,
                     kernel.scale**2, kernel.scale**2)
        config = json.loads((ROOT / "configs/model_competition/B.json").read_text())
        config.update(hidden=12, device="cpu")
        scales = {name: kernel.scale * 10 for name in ("G", "E", "Y")}
        checkpoint = folder / "test.pt"
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        cls.model, cls.summary = fit(data, base, 17, config, checkpoint, scales)
        cls.loaded = SetModel.load(checkpoint, base)

    def test_isolation_and_balanced_tasks(self):
        for episode in self.episodes:
            q, load = episode.query[0]
            with self.assertRaises(ValueError):
                episode.grid.actual[q, load, 0]
            with self.assertRaises(ValueError):
                episode.grid.actual[*episode.support[0, :2], 1]
            ge, r = query_targets(self.data, self.data.record, episode)
            assert_allclose(ge, self.data.ge[tuple(episode.query.T)])
            assert_allclose(r, self.data.r[episode.configs])
        self.assertEqual(self.summary["tasks_per_budget"], {str(b): 2 for b in BUDGETS})
        with self.assertRaises(ValueError):
            train_episodes(self.data, SimpleNamespace(role="Validation"))

    def test_public_projection_and_invariance(self):
        ep = self.episodes[0]
        for view in ("full", "no_orientation", "native", "no_load", "no_physical"):
            request = ep.request(8, "A", view)
            request["query"] = request["query"][:18]
            parsed = Request.parse(request)
            assert_allclose(public_observations(parsed, self.model.y_scale),
                            observed_rows(ep.grid, ep.support[:8], view, self.model.y_scale))
            a = self.model.predict(request)
            fast = self.model.prepare(ep.grid, view).condition(ep, 8).predict("A")
            assert_allclose(a.y_hat, fast.y_hat[:18], rtol=1e-5, atol=2e-7)
            assert_allclose(a.field.marginal, fast.field.marginal[:3], atol=1e-10)
            request["support"].reverse()
            b = self.loaded.condition(request)
            assert_allclose(a.y_hat, b.predict("A").y_hat, rtol=1e-5, atol=1e-7)
            assert_allclose(a.field.mean * .4, b.predict("B").field.mean, atol=1e-7)
            assert_allclose(a.g_hat, b.predict("B").g_hat, atol=1e-7)
            request["query"][0]["obs_tcp_position_m"] = visible([0., 0., 0.])
            with self.assertRaises(ValueError):
                self.model.predict(request)

    def test_largest_budget_and_hidden_load(self):
        ep = self.episodes[0]
        fast = self.model.prepare(ep.grid, "no_load").condition(ep, 512)
        a, b = fast.predict("A"), fast.predict("B")
        assert_allclose(a.g_hat[:6], np.tile(a.g_hat[0], (6, 1)), atol=1e-7)
        assert_allclose(a.e_hat, b.e_hat)
        self.assertEqual(a.field.covariance([4, 0, 5]).shape, (18, 18))
