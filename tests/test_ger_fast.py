from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from docs.geu_v5.geu_v5.physics import chart_exp
from src.models.ger_v0.data import Grid, visible
from src.models.ger_v0.fast import condition
from src.models.ger_v0.probability import ConditionedSupport, Kernel
from src.models.ger_v0.public import Observation


class FastGPTests(unittest.TestCase):
    def test_dense_identity_partial_channels_and_repeat_reuse(self):
        rng = np.random.default_rng(41)
        kernel = Kernel(.32, .37, np.array([.1, .2, .3, .0001, .0002, .0003]))
        base = SimpleNamespace(visible_kernel=kernel, hidden_kernel=kernel, joint_scale=np.ones(6),
                               shared_error=kernel.scale**2 * .02, row_error=kernel.scale**2 * .05)
        q = rng.uniform(-1., 1., (11, 6))
        nominal = np.tile(np.eye(4), (11, 3, 1, 1))
        nominal[..., :3, 3] = rng.normal(size=(11, 3, 3))
        y = rng.normal(size=(11, 3, 1, 6)) * kernel.scale
        actual = chart_exp(y) @ nominal[:, :, None]
        grid = Grid(q, nominal, np.arange(3.), np.zeros((3, 3)),
                    {"joint_limits_rad": visible(np.tile([-2., 2.], (6, 1)))}, actual)
        episode = SimpleNamespace(configs=np.arange(5, 11), indices=np.repeat(np.arange(6), 3))
        support = np.array([(i, j, 0) for i in range(5) for j in range(3)])[:12]
        s = rng.normal(size=(12, 12)) * np.tile(kernel.scale, 2)
        p = rng.normal(size=(18, 12))
        for view in ("full", "no_orientation", "native"):
            context = condition(base, grid, view, episode, support, s, p)
            obs = []
            for (i, j, k), center in zip(support, s[:, :6] + s[:, 6:], strict=True):
                measured = actual[i, j, k]
                rotation = None if view == "no_orientation" else measured[:3, :3]
                obs.append(Observation(measured[:3, 3], rotation).local_model(nominal[i, j], center))
            coordinates = q if view == "native" else q / 4
            reference = ConditionedSupport(kernel, coordinates[support[:, 0]], obs,
                                           base.shared_error, base.row_error)
            for task in ("A", "B"):
                result = context.predict(task).field
                expected = reference.predict(coordinates[episode.configs], task)
                assert_allclose(result.mean, expected.mean, atol=1e-12)
                assert_allclose(result.marginal, expected.marginal, atol=1e-12)
                assert_allclose(result.covariance([4, 1, 2]), expected.covariance([4, 1, 2]), atol=1e-12)
                pairs = np.array([[1, 2], [4, 1], [5, 5]])
                assert_allclose(result.covariance_pairs(pairs), expected.covariance_pairs(pairs), atol=1e-12)
                self.assertAlmostEqual(result.logpdf(expected.mean), expected.logpdf(expected.mean))
