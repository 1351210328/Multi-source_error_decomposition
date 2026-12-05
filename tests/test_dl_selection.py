"""Frozen scoring units, paired decisions and ordered validation events."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from src.model_competition.evaluation_scores import Panel
from src.model_competition.metrics import COORDINATES, score_pair, train_reference
from src.model_competition.selection import (
    Candidate, Monitor, coordinates, f_gate, retain, shortlist, sign_off,
)
from src.model_competition.validation import combine, installation, public_request
from src.models.ger_v0.fast import condition
from src.models.ger_v0.probability import Kernel
if __package__:
    from .test_competition_evaluation import fixture
else:
    from test_competition_evaluation import fixture


def stats(n=2120, value=1.):
    return dict(ids=np.arange(n), models=np.repeat(np.arange(53), n//53),
                core=np.full((n, 13, 14), value, dtype=float),
                system_es=np.full((n, 13), value, dtype=float))


class ScoreTests(unittest.TestCase):
    def test_joint_nll_and_units(self):
        folds, truth, sigma = fixture()
        ep = folds[0]
        kernel = Kernel(.4, .3, sigma)
        base = SimpleNamespace(visible_kernel=kernel, hidden_kernel=kernel, joint_scale=np.ones(6),
                               shared_error=sigma**2, row_error=sigma**2)
        context = condition(base, ep.grid, "full", ep, ep.support[:8], np.zeros((8, 12)),
                            np.zeros((len(ep.query), 12)))
        pair = tuple(context.predict(task) for task in "AB")
        panel = Panel(ep, [.8, 1.1], 12)
        reference = dict(axis=sigma, ge_axis=np.tile(sigma, 2),
                         ge=[1., 2., 3., 4.], r=[5., 6.])
        core, aux = score_pair(ep, truth, pair, panel, reference)
        self.assertEqual(len(COORDINATES), len(core))
        assert_allclose(core[0], np.mean(np.sum(truth["G"][tuple(ep.query.T)][:, :3]**2, axis=1)))
        for repeat, pred in enumerate(pair):
            observed = truth["R"][ep.configs, repeat]
            expected = np.mean([-pred.field.logpdf(observed[block], block, units_scale=sigma)
                                / (6*len(block)) for block in panel.blocks])
            self.assertAlmostEqual(core[8 + 5*repeat], expected)
            self.assertAlmostEqual(core[7 + 5*repeat],
                                   np.sum((pred.field.mean[:, 3:]-observed[:, 3:])**2, axis=1).mean()/36)
        self.assertTrue((np.diff(aux["coverage"], axis=1) >= 0).all())
        self.assertTrue((aux["joint"][:, 1:] > 0).all())
        factor = np.zeros((len(ep.query), 12, 2))
        _, zeros = score_pair(ep, truth, (*pair, factor), panel, reference)
        self.assertAlmostEqual(aux["system_es"], zeros["system_es"])
        factor[:] = .01
        for independent in (True, False):
            other, latent = score_pair(ep, truth, (*pair, factor), panel, reference,
                                       independent=independent)
            self.assertNotEqual(aux["system_es"], latent["system_es"])
            assert_allclose(core, other)
        with self.assertRaises(ValueError):
            score_pair(ep, truth, pair[::-1], panel, reference)

    def test_masked_request_and_data_boundary(self):
        folds, _, _ = fixture()
        ep = folds[0]
        with patch("src.model_competition.validation.BUDGETS", (8, 12)):
            request = next(public_request(ep, "native", "fixture"))
            self.assertIsNone(request.robot.limits)
            self.assertIsNotNone(request.observations[0].orientation)
            position = next(public_request(ep, "no_orientation", "fixture"))
            self.assertIsNone(position.observations[0].orientation)
            self.assertIsNone(request.query[0].mass)
            self.assertIsNone(request.support[0].com)
            self.assertIsNone(request.query[0].flange)
            before = request.observations[0].position.copy()
            ep.grid.actual[ep.configs] = np.nan
            after = next(public_request(ep, "native", "fixture"))
            assert_allclose(before, after.observations[0].position)
        with self.assertRaises(ValueError):
            installation(None, SimpleNamespace(role="Test-ID"), 0, None, None)
        with self.assertRaises(ValueError):
            train_reference(SimpleNamespace(records=lambda _: []))

    def test_paired_complement(self):
        rows = [SimpleNamespace(directory=i, model=0) for i in range(2)]
        panels = [dict(ids=[i], models=[0], core=[i]) for i in (1, 0)]
        assert_allclose(combine(panels, rows)["core"], [0, 1])
        with self.assertRaises(ValueError):
            combine(panels * 2, rows)


class DecisionTests(unittest.TestCase):
    def test_squared_first(self):
        data = np.zeros((2, 13, 14))
        data[1] = 16.
        data[:, :, -1] = -4.
        data[0, 0, 0] = 100.
        values = coordinates(data, [.5, .5])[0]
        self.assertEqual(values.shape, (196,))
        self.assertAlmostEqual(values[0], np.sqrt(8 + 50/13))
        self.assertAlmostEqual(values[14], np.sqrt(58))
        self.assertAlmostEqual(values[13], -4.)

    def test_pareto_and_protection(self):
        baseline = Candidate("a", 5, [stats()])
        better = Candidate("b", 10, [stats(value=.8)])
        tied = Candidate("c", 15, [stats(value=.8)])
        result = retain([tied, baseline, better])
        self.assertEqual(result["keep"], ["b"])
        self.assertEqual(set(result["raw"]), {"b", "c"})
        self.assertEqual(len(result["pairs"][0]["ci"][0]), 196)
        better.panels[0]["core"][:, 0, 0] = 1.2
        guarded = retain([baseline, better])
        self.assertEqual(guarded["raw"], ["b"])
        self.assertEqual(guarded["keep"], ["a", "b"])
        incomplete = Candidate("missing", 10, [stats(424)])
        with self.assertRaises(ValueError):
            retain([incomplete])
        with self.assertRaises(ValueError):
            retain([baseline, better], "configuration")

    def test_hyperparameter_and_architecture(self):
        a = Candidate("a", 10, [stats()], params=200)
        b = Candidate("b", 10, [stats()], params=100)
        self.assertEqual(shortlist([a, b], 1)["selected"], ["b"])
        self.assertEqual(retain([a, b], "architecture")["keep"], ["a", "b"])
        b.panels[0]["core"][:, :, 0] = .8
        b.panels[0]["core"][:, :, 1] = 1.5
        self.assertEqual(set(shortlist([a, b], 1)["review"]), {"a", "b"})
        with self.assertRaises(ValueError):
            sign_off({"keep": ["a"]}, "b", {}, "owner", "because")

    def test_f_gate(self):
        e = Candidate("E", 30, [stats()])
        f = Candidate("F", 30, [stats()])
        f.panels[0]["system_es"] *= .9
        self.assertTrue(f_gate(f, e, [.1]*3, [.1]*3)["promote"])
        self.assertTrue(f_gate(f, e, [0]*3, [0]*3)["require_F7"])
        f.panels[0]["core"][:, :, -1] *= 2
        self.assertFalse(f_gate(f, e, [.1]*3, [.1]*3)["promote"])

    def test_monitors_trigger_and_stop(self):
        monitor = Monitor()
        events = []
        panel = stats()
        for epoch in range(1, 21):
            small = stats(424, .5 if 6 <= epoch <= 9 else 1.)
            if monitor.observe(epoch, [small]*3):
                events.append(epoch)
                with self.assertRaises(ValueError):
                    monitor.observe(epoch+1, [small]*3)
                stop = monitor.complete(Candidate(str(epoch), epoch, [panel]*3))
                self.assertEqual(stop, epoch == 20)
        self.assertEqual(events, [5, 7, 10, 15, 20])
        self.assertEqual(monitor.review(), [4, 6])
        self.assertEqual(monitor.decision["keep"], ["5"])
