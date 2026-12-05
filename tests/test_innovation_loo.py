"""Frozen Phase 3 command-LOO diagnostic versus literal, uncached folds."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose
import torch

from src.model_competition.loo_probe import CONFIG, _folds, _nominal, _selected, sample
from src.model_competition.training import config_hash, record
from src.models.ger_v0.data import digest, json_read
from src.models.ger_v0.train import revision
from src.models.ger_neural import NeuralCenter, fit_graph_stats
from src.models.ger_probability import centers, held_out_requests
from src.models.ger_v0.public import Observation, Request

if __package__:
    from .test_neural import fixture
else:
    from test_neural import fixture


class LeaveOneOutTests(unittest.TestCase):
    def test_hashed_one_per_type(self):
        rows = [SimpleNamespace(directory=f"{i}.{j}", role="Train", signature=str(i))
                for i in range(53) for j in range(4)]
        self.assertEqual(len(sample(rows, "Train")), 53)
        self.assertEqual(len({r.signature for r in sample(rows, "Train")}), 53)
        self.assertEqual(sample(rows, "Train"), sample(rows[::-1], "Train"))
        monitor = [SimpleNamespace(directory=f"{i}.{j}", role="Validation", signature=str(i))
                   for i in range(53) for j in range(8)]
        self.assertEqual(len(sample(monitor, "Validation")), 53)
        with self.assertRaises(ValueError):
            sample(rows, "Validation")
        with self.assertRaises(ValueError):
            sample(rows[4:], "Train")

    def test_selected_refinement_pointer_and_decision_hash(self):
        protocol = json_read(CONFIG)
        self.assertEqual(protocol["refine_epochs"], 6)
        pilot = SimpleNamespace(data=SimpleNamespace(fingerprint="diagnostic"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = root / "result.json"
            cfg = dict(model="G", epochs=protocol["refine_epochs"])
            key = config_hash(cfg)
            folder = root / key / "epoch_006_run"
            folder.mkdir(parents=True)
            record(selection, dict(candidate=cfg, checkpoint=str(folder), endpoints={key: str(folder)},
                                   decision=dict(review=[], selected=[key])))
            record(root / "receipt.json", dict(status="complete", protocol=digest(CONFIG),
                    fingerprint="diagnostic", commit=revision(), result_sha256=digest(selection),
                    seed=protocol["pilot_seed"]))
            record(folder.parent / "completed_006.json", dict(path="other_run"))
            with self.assertRaisesRegex(ValueError, "pointer changed"):
                _selected(pilot, selection)
            with selection.open("a") as file:
                file.write(" ")
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                _selected(pilot, selection)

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
