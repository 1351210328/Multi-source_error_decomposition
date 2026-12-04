from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
from numpy.testing import assert_allclose

from docs.geu_v5.geu_v5.physics import chart_exp
from src.models.ger_v0.data import Grid, visible
from src.models.ger_v0.fast import condition
from src.models.ger_v0.probability import Kernel
from src.model_competition.evaluation import evaluate_pair, summarize
from src.model_competition.evaluation_panel import compositions, masked_order
from src.model_competition.evaluation_scores import Oracle, Panel
from src.model_competition.evaluation_report import weights, rank, details, scores, compare


def fixture():
    rng = np.random.default_rng(91)
    q = rng.uniform(-1, 1, size=(40, 6))
    nominal = np.tile(np.eye(4), (40, 6, 1, 1))
    sigma = np.array([.1]*3 + [.0001]*3)
    g, e = rng.normal(size=(2, 40, 6, 6))*sigma
    r = rng.normal(size=(40, 3, 6))*sigma
    total = (g+e)[:, :, None] + r[:, None]
    grid = Grid(q, nominal, np.array([0., .1, .25, .5, .25, .25]), np.zeros((6, 3)),
                {"joint_limits_rad": visible(np.tile([-1., 1.], (6, 1)))}, chart_exp(total))
    folds = []
    for f in (0, 1):
        ids = np.arange(f*20, (f+1)*20)
        query = np.array([(i, j) for i in ids for j in range(6)])
        folds.append(SimpleNamespace(grid=grid, fold=f, query=query, configs=ids,
                                     coordinates=q[ids]/2, indices=np.repeat(np.arange(20), 6)))
    for f in (0, 1):
        folds[f].support = np.column_stack([folds[1-f].query, np.zeros(120, dtype=int)])
    return folds, dict(G=g, E=e, R=r, total=total), sigma


class EvaluationTest(unittest.TestCase):
    def test_v2_panel_prefixes(self):
        folds, _, _ = fixture()
        for anchor in range(5):
            cases = compositions(*folds, "fixture", anchor)
            for key, rows in cases.items():
                self.assertEqual(len(np.unique(rows[:32, 0])), 11)
                self.assertEqual(len(np.unique(rows, axis=0)), 60)
                self.assertFalse(np.intersect1d(rows[:, 0], folds[0].configs).size)
                self.assertEqual(rows[0, 0], cases["spread_wide"][0, 0])
                np.testing.assert_array_equal(rows[:, 1], cases["spread_"+key.split("_")[1]][:, 1])
            np.testing.assert_array_equal(cases["spread_wide"][:, 0], cases["spread_narrow"][:, 0])
        rotated = masked_order(folds[0], "fixture")
        self.assertFalse(np.array_equal(rotated.query, folds[0].query))
        np.testing.assert_array_equal(rotated.query[:, 0], folds[0].query[:, 0])

    def test_joint_scores_and_macroaggregation(self):
        folds, truth, sigma = fixture()
        episode = folds[0]
        kernel = Kernel(.4, .2, sigma)
        base = SimpleNamespace(visible_kernel=kernel, hidden_kernel=kernel, joint_scale=np.ones(6),
                               shared_error=sigma**2, row_error=sigma**2)
        def prepare(ep, budget, support):
            return condition(base, ep.grid, "full", ep, support, np.zeros((budget, 12)),
                             np.zeros((len(ep.query), 12)))
        panel = Panel(episode, [.8, 1.1], 12)
        keys = episode.support[:8]
        oracle = Oracle(episode, keys, "UR5", truth)
        scales = dict.fromkeys("GERY", sigma)
        result = list(evaluate_pair("A", SimpleNamespace(condition=prepare), episode, episode,
                                    keys, truth, panel, oracle, scales, np.zeros((2, 5, 2))))
        self.assertEqual([item[0] for item in result], ["A", "B"])
        ref = prepare(episode, 8, keys).predict("A").field
        nll = np.mean([-ref.logpdf(truth["R"][episode.configs[block], 0], block, units_scale=sigma)
                       / (6*len(block)) for block in panel.blocks])
        self.assertAlmostEqual(result[0][1]["joint"][0], nll)
        rows = [summarize([score], [sample]) for _, score, sample in result]
        data = {k: np.stack([[row[k] for row in rows]]*3) for k in rows[0]}
        w = weights(["x", "x", "y"], 1234, 10)
        assert_allclose(w[:, :2].sum(1), .5)
        assert_allclose(w[:, 2], .5)
        macro = scores(data, w, scales)
        assert_allclose(macro["joint_nll"][:, 0], nll)
        detail = details(data, w[0], 0)
        assert_allclose(detail["closure_max"], 0., atol=1e-14)
        assert_allclose(np.array(detail["strata"])[..., 0].sum(axis=2), 1.)
        self.assertLessEqual(detail["pose_p95_bounds"][0][0], detail["pose_p95_bounds"][1][0])
        self.replay(data, scales)

    def replay(self, data, scales):
        from src.model_competition.evaluation import CELLS
        names = ["A", "B_17", "B_29", "B_43", "C", "D", "B0", "B1"]
        arrays = {f"{name}/{key}": x[0] for name in names for key, x in data.items()
                  if name != "B0" or key in ("Y_mse", "pose_mse", "knots")}
        arrays["support"] = np.ones(12)
        dtype = [(k, "f8", v.shape) for k, v in arrays.items()]
        block = np.empty(1, dtype=dtype)
        for key, value in arrays.items():
            block[key] = value
        with TemporaryDirectory() as directory, patch(
                "src.model_competition.evaluation_report.BUDGETS", (8,)), patch(
                "src.model_competition.evaluation_report.weights",
                lambda labels, seed: weights(labels, seed, 10)):
            root = Path(directory)
            path = root/"detail"/"sample"
            path.mkdir(parents=True)
            for cell in CELLS:
                np.save(path/f"{cell}.npy", block)
            (path/"complete.json").write_text('{"worker_peak_rss_kib":100,"unavailable":[]}')
            records = [SimpleNamespace(model="UR5", directory="sample")]
            result = compare(root, records, names, scales, 71, {})
            self.assertEqual(result["models"], 1)
            self.assertEqual(result["mean_rank"]["A"], 2.5)

    def test_ranking_excludes_width_until_tie(self):
        a = np.ones((13, 2, 16))
        b = a.copy()
        b[..., 12] = 0.
        self.assertEqual(rank({"A": a, "B": b})["order"], ["B", "A"])
        b[..., 0] += .1
        self.assertEqual(rank({"A": a, "B": b})["order"], ["A", "B"])
