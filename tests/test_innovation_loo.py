"""Frozen Phase 3 command-LOO diagnostic versus literal, uncached folds."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose
import torch

from src.model_competition.loo_probe import _folds, _nominal, sample
from src.models.ger_neural import NeuralCenter, fit_graph_stats
from src.models.ger_probability import centers, held_out_requests
from src.models.ger_v0.public import Observation, Request

if __package__:
    from .test_neural import fixture
else:
    from test_neural import fixture


class LeaveOneOutTests(unittest.TestCase):
    def test_hashed_four_per_type(self):
        rows = [SimpleNamespace(directory=f"{i}.{j}", role="Train", signature=str(i))
                for i in range(53) for j in range(16)]
        self.assertEqual(len(sample(rows, "Train")), 212)
        self.assertEqual(sample(rows, "Train"), sample(rows[::-1], "Train"))
        with self.assertRaises(ValueError):
            sample(rows, "Validation")
        with self.assertRaises(ValueError):
            sample(rows[16:], "Train")

    def test_cached_nominal_only_and_complement_isolation(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(17)
        episode, base, physics, scales = fixture()
        request = Request.parse(episode.request(16, "A", "full"))
        config = dict(hidden=12, graph_stats=fit_graph_stats([episode.grid]))
        fallback = NeuralCenter("B", base, scales, config).eval()
        for kind in "BEFG":
            model = NeuralCenter(kind, base, scales, config, physics, fallback).eval()
            for loo in (False, True):
                nominal = _nominal(model, request)
                fast, timing = _folds(request, nominal, loo)
                self.assertEqual(timing[0], 8 if loo else 5)
                reference, _ = centers(request, model.centers, "X6b", leave_one_out=loo)
                assert_allclose(fast, reference, atol=1e-6, rtol=1e-5)
                held, _ = next(held_out_requests(request, leave_one_out=loo))
                obs = list(request.observations)
                for i in held:
                    obs[i] = Observation(np.ones(3), np.eye(3))
                changed = replace(request, observations=tuple(obs))
                after, _ = _folds(changed, _nominal(model, changed), loo)
                assert_allclose(fast[held], after[held], rtol=0, atol=0)
