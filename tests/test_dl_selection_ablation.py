"""Configuration and probability controls, independent of real data or checkpoints."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from src.model_competition.neural_ablation import (
    bind, catalogue, fit_ard, replay, triggers, x1_targets,
)
if __package__:
    from .test_innovation_probability import fixture, specification
else:
    from test_innovation_probability import fixture, specification


class AblationTests(unittest.TestCase):
    def test_catalog(self):
        rules = catalogue()
        expected = {f"{kind}{i}" for kind, n in zip("BEFGX", (8, 7, 8, 11, 7))
                    for i in range(1, n+1)} - {"X6"} | {"X6a", "X6b"}
        self.assertEqual(set(rules), expected)
        for code, rule in rules.items():
            for value in rule.get("values", [None]):
                model = "B" if code.startswith("X") else code[0]
                spec = bind(code, model, {}, "a"*64, value=value)
                self.assertEqual(spec["config"]["ablation"], code)
                self.assertEqual(spec["seeds"], [17, 29, 43])
                self.assertEqual(len(spec["budgets"]), 13)
                if value is not None:
                    self.assertEqual(spec["config"][rule["module"]], value)
        with self.assertRaises(ValueError):
            bind("B1", "G", {}, "a"*64)
        with self.assertRaises(ValueError):
            bind("E5", "E", {}, "bad", value=64)
        self.assertEqual(bind("F1", "F", {}, "c"*64, matched="b"*64)["execution"], "reuse")
        self.assertEqual(x1_targets([dict(model="B", epoch=5, latency=1., config_sha256="b"*64)]), ["B"])
        evidence = np.ones((2, 196))
        evidence[:, 14+9*14] = -1.
        self.assertEqual(triggers(dict(ci=evidence), [0.]*3, [.1]*3, True),
                         dict(E5=True, F7=False, G11=True))

    def test_frozen_replays(self):
        base, request, _, _ = fixture()

        def centers(req):
            return np.zeros((len(req.support), 12)), np.zeros((len(req.query), 12))

        def run(code, **kwargs):
            kind = "F" if code == "F8" else "B"
            spec = bind(code, kind, {}, "a"*64)
            model = SimpleNamespace(base=base, kind=kind, variant=code, centers=centers,
                                    system_factor=lambda r: np.zeros((len(r.query), 12, 2)))
            stats = specification(base, 12, spec["mode"], "C")
            return replay(spec, request, model, stats, **kwargs)[0].field

        ref = run("X6a")
        alternate = run("X6b")
        self.assertFalse(np.array_equal(ref.mean, alternate.mean))
        assert_allclose(run("X5").mean, ref.mean)
        white = run("X2")
        assert_allclose(white.mean, ref.mean)
        assert_allclose(white.marginal, ref.marginal)
        assert_allclose(white.covariance([0, 2])[:6, 6:], 0.)
        self.assertTrue(np.isfinite(white.logpdf(ref.mean)))
        prior = run("F8")
        assert_allclose(prior.mean, 0.)
        assert_allclose(prior.marginal[0], np.diag(base.hidden_kernel.scale**2))
        means = np.ones((2, len(request.query_q), 6))
        head = SimpleNamespace(predict=lambda r: (means, 2*means))
        point = run("X3", head=head)
        assert_allclose(point.mean, 1.)
        assert_allclose(point.marginal[0], 2*np.eye(6))
        rng = np.random.default_rng(16)
        r = rng.normal(size=(len(request.query_q), 3, 6))*base.hidden_kernel.scale
        lengths = fit_ard([(request.query_q, r)], base.hidden_kernel)
        self.assertTrue(np.all(lengths > 0))
        ard = run("X7", lengths=lengths)
        self.assertTrue(np.isfinite(ard.logpdf(ref.mean)))
