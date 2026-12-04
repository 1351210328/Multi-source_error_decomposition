import unittest

import numpy as np
from numpy.testing import assert_allclose

from src.model_competition.controls import Control
from src.models.ger_v0.train import fit, Settings
from test_ger_v0 import Fixture


class ControlTests(unittest.TestCase):
    def test_competition_fit_and_controls(self):
        data = Fixture()
        aux = {}
        models, scales, _, report = fit(data, Settings(ridge_alphas=(.01,), gp_installations=5,
                                                       gp_iterations=2), competition=aux)
        self.assertEqual(report["gp"]["visible"]["installations"], 5)
        model = models[.01]
        record = data.records("Validation")[0]
        grid = data.grid(record, observations=True)
        episode = data.episodes(record, grid)[0]
        for view in ("full", "no_orientation", "native"):
            for name in ("A", "B0", "B1"):
                control = Control(model, name, aux.get(name, model.coefficients), scales)
                context = control.prepare(grid, view).condition(episode, 8)
                for task in "AB":
                    pred = context.predict(task)
                    self.assertEqual(pred.y_hat.shape, (len(episode.query), 6))
                    self.assertTrue(np.isfinite(pred.y_hat).all())
                    if name == "A":
                        reference = model.predict(episode.request(8, task, view))
                        assert_allclose(pred.y_hat, reference.y_hat, atol=1e-10)
                    if name == "B1":
                        assert_allclose(pred.field.covariance([1, 3]), np.diag(np.tile(scales["R"]**2, 2)))
                        assert_allclose(pred.field.covariance_pairs(np.array([[1, 3]])), 0.)
                        assert_allclose(pred.field.marginal[0], np.diag(scales["R"]**2))
