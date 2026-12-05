"""Regression tests for training state, public predictions and pilot controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from src.model_competition.interface import Predictor, predict
from src.model_competition.pilot import screen, refine
from src.model_competition.training import Trainer, seed_all, load_state
from src.models.ger_neural import NeuralCenter
from src.models.ger_v0.data import VIEWS
from test_neural import fixture


class Integration(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ep, self.base, self.physics, self.scales = fixture()
        self.config = dict(screen("B")[0], epochs=4, dropout=.1)

    def test_screen(self):
        for kind in "BEFG":
            candidates = screen(kind)
            self.assertEqual(len(candidates), 4)
            self.assertEqual(len({str(c) for c in candidates}), 4)
            self.assertEqual(refine(candidates[0])[1]["epochs"], 30)

    def test_interface(self):
        for view in VIEWS:
            for kind in "BEFG":
                b = NeuralCenter("B", self.base, self.scales, self.config)
                network = NeuralCenter(kind, self.base, self.scales, screen(kind)[0], self.physics, b)
                inference = Predictor(network.eval(), {}, scheme="A")
                request = self.ep.request(8, "B", view)
                result = predict(inference, request, view)
                self.assertEqual(result["support_budget"], 8)
                self.assertEqual(result["task_id"], "B")
                self.assertEqual(result["r_mean"].shape, (8,6))
                self.assertEqual(result["r_cov_joint"]([1,0]).shape, (12,12))
                np.testing.assert_allclose(result["y_mean"], result["g_mean"]+result["e_mean"]
                                           +result["r_mean"][self.ep.indices])
                request["query"][0]["actual"] = 999
                with self.assertRaises(ValueError):
                    predict(inference, request, view)

    def test_exact_resume(self):
        def build(seed):
            seed_all(seed)
            network = NeuralCenter("B", self.base, self.scales, self.config)
            return Trainer(network, self.config, dict(seed=seed), 3, "cpu")

        data = SimpleNamespace(train_labels=lambda _: (np.zeros((264,2,12)), None))
        rows = [SimpleNamespace(role="Train", directory=str(i)) for i in range(3)]
        with TemporaryDirectory() as directory, patch("src.model_competition.training.train_episodes",
                return_value=[self.ep]*2), patch("src.model_competition.training.training_order",
                return_value=("full", "prefix", self.ep.support)):
            path = Path(directory) / "model.pt"
            trainer = build(17)
            log = trainer.run_epoch(data, rows)
            trainer.save(path, log)
            with self.assertRaises(FileExistsError):
                trainer.save(path, log)
            expected = trainer.run_epoch(data, rows)
            with self.assertRaises(ValueError):
                build(29).restore(path)
            replica = build(17)
            replica.restore(path)
            actual = replica.run_epoch(data, rows)
            self.assertEqual(actual["losses"], expected["losses"])
            self.assertEqual(actual["scheduler_step"], 2)
            for p, q in zip(trainer.model.parameters(), replica.model.parameters(), strict=True):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
            with path.open("ab") as stream:
                stream.write(b"mismatch")
            with self.assertRaises(ValueError):
                load_state(path)
