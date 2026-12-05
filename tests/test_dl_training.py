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
from src.model_competition.training import Trainer, seed_all, load_state, task_slot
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
            self.assertEqual({c["epochs"] for c in candidates}, {3})
            self.assertEqual(refine(candidates[0])[1]["epochs"], 6)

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

    def test_rating_hidden(self):
        request = self.ep.request(8, "A", "no_load")
        request["robot_nominal"]["payload_rating_kg"] = {"mask": True, "value": 3.}
        with self.assertRaisesRegex(ValueError, "rating"):
            predict(None, request, "no_load")

    def test_task_cycle(self):
        for item in (0, 1, 9, 565, 847):
            odd, directions = [], []
            for epoch in range(1, 41):
                slots = [task_slot(item, epoch, fold) for fold in (0, 1)]
                self.assertEqual(sum(s % 2 for s in slots), 1)
                directions.append(slots[0] % 2)
                odd.extend(s for s in slots if s % 2)
            self.assertTrue(all(x != y for x, y in zip(directions, directions[1:])))
            self.assertEqual(len({(s // 2 % 8, s // 16 % 5) for s in odd}), 40)

    def test_frozen_fallback_batch(self):
        net = NeuralCenter("B", self.base, self.scales, self.config)
        config = dict(self.config, model="G", batch=1)
        trainer = Trainer(net, config, dict(seed=17), 2, "cpu")
        data = SimpleNamespace(train_labels=lambda _: (np.zeros((264,2,12)), None))
        rows = [SimpleNamespace(role="Train", directory=str(i)) for i in range(2)]
        active = next(net.parameters()).square().mean()
        frozen = {"loss": active.detach()}
        with patch("src.model_competition.training.train_episodes", return_value=[self.ep]*2), \
                patch("src.model_competition.training.training_order",
                      return_value=("full", "prefix", self.ep.support)), \
                patch.object(net, "loss_fold", side_effect=[frozen, frozen, {"loss":active}, frozen]):
            report = trainer.run_epoch(data, rows)
        self.assertEqual(report["frozen_batches"], 1)
        self.assertEqual(report["routes"]["full/frozen_fallback"], 3)
        self.assertEqual(report["update_count"], 1)
        self.assertEqual(report["scheduler_step"], 1)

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
