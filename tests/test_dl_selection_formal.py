"""Offline orchestration tests with manufactured panels and no training callback."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import torch

from src.model_competition.formal import run_formal
from src.model_competition.full_training import FullTraining, _validate_launch
from src.model_competition.pilot import FOLDS
from src.model_competition.interface import Predictor
from src.model_competition.training import config_hash
from src.model_competition.validation import baseline_pair, prefix_predictions, public_request, evaluate
from src.models.ger_neural import NeuralCenter
from src.models.ger_v0.data import digest, VIEWS
from src.models.ger_v0.public import Request
from src.models.ger_v0.data import BUDGETS, Episode, Grid
from types import SimpleNamespace
if __package__:
    from .test_dl_selection import stats
    from .test_neural import fixture
else:
    from test_dl_selection import stats
    from test_neural import fixture


class FormalTests(unittest.TestCase):
    def test_prior_baselines_against_original_entry(self):
        episode, base, physics, _ = fixture()
        for view in VIEWS:
            raw = episode.request(8, "A", view)
            parsed = Request.parse(raw)
            for model in (base, physics, physics.joint()):
                original = model.condition(raw)
                for pred in baseline_pair(model, parsed):
                    ref = original.predict(pred.task)
                    assert_allclose(pred.y_hat, ref.y_hat, atol=1e-13)
                    assert_allclose(pred.field.covariance(), ref.field.covariance(), atol=1e-13)

    def test_vectorized_prefix_boundary(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        episode, base, _, scales = fixture()
        network = NeuralCenter("B", base, scales, {}).eval()
        predictor = Predictor(network, {}, scheme="A")
        for view in ("full", "no_physical", "no_orientation"):
            grouped = prefix_predictions(episode, view, predictor)
            for public in public_request(episode, view, "fixture"):
                support, query, _ = grouped[len(public.support)]
                a, b = network.centers(public)
                assert_allclose(support, a, atol=1.e-6)
                assert_allclose(query, b, atol=1.e-6)
        self.assertIsNone(prefix_predictions(episode, "native", predictor))

    def test_formal_gate(self):
        with self.assertRaises(PermissionError):
            run_formal({}, None, None, None)
        with self.assertRaises(PermissionError):
            _validate_launch({"readiness":"FAIL"})

    def test_g_reuses_earliest_retained_seed_matched_shadow_set(self):
        import json

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hashes = {}
            for seed in (17, 29, 43):
                folder = root / str(seed)
                folder.mkdir()
                hashes[str(seed)] = {}
                for name in FOLDS:
                    path = folder / (name + ".pt")
                    path.write_text(name, encoding="utf8")
                    hashes[str(seed)][str(path)] = digest(path)
            summary = dict(status="V1_COMPLETE", model="B", decision=dict(keep=["10","5"]),
                           retained_artifacts={"5":hashes})
            (root / "v1.json").write_text(json.dumps(summary), encoding="utf8")
            instance = FullTraining.__new__(FullTraining)
            instance.args = SimpleNamespace()
            instance.config = dict(model="G", fallback=str(root))
            instance.set_seed(29)
            self.assertEqual(instance.args.fallback, root / "29")
            (root / "29/shadow0.pt").write_text("changed", encoding="utf8")
            with self.assertRaises(ValueError):
                instance.set_seed(29)

    def test_validation_installation_all_budgets(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        ep, base, _, scales = fixture()
        rng = np.random.default_rng(828)
        q = rng.uniform(-1., 1., size=(400, 6))
        q[:200, 0] -= 2.
        q[200:, 0] += 2.
        nominal = np.tile(np.eye(4), (400, 6, 1, 1))
        actual = np.repeat(nominal[:, :, None], 3, axis=2)
        grid = Grid(q, nominal, np.arange(6.), np.zeros((6,3)), ep.grid.robot, actual)
        tables = dict(budgets=BUDGETS)
        rows = np.array([(i,j,0) for i in range(400) for j in range(6)])
        halves = np.split(rows, 2)
        for f in range(2):
            tables[f"fold{f}_R1_query"] = halves[f]
            tables[f"fold{f}_R2_query"] = halves[f] + [0, 0, 1]
            tables[f"fold{f}_R1_support"] = halves[1-f][:512]
        folds = [Episode(grid, tables, f) for f in range(2)]
        rec = SimpleNamespace(role="Validation", directory="fake", model="model")
        zeros = np.zeros((400,6,6))
        data = SimpleNamespace(records=lambda _: [rec], grid=lambda *a, **kw: grid,
                               episodes=lambda *a: folds,
                               validation_labels=lambda _: dict(G=zeros,E=zeros,R=zeros[:,:3]))
        ref = dict(ge=np.ones(4), r=np.ones(2), ge_axis=np.ones(12), axis=scales["R"], cuts=[.3,.6])
        network = NeuralCenter("B", base, scales, {}).eval()
        panel = evaluate(data, [rec], Predictor(network, {}, scheme="A"), ref)
        self.assertEqual(panel["core"].shape, (1,13,14))
        self.assertEqual(panel["coverage"].shape, (1,13,2,3,6))
        self.assertTrue(np.isfinite(panel["core"]).all())

    @patch("src.model_competition.formal.revision", return_value="a"*40)
    def test_resume_after_scoring_interruption(self, _):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dummy = root / "synthetic"
            dummy.write_text("simulated training state", encoding="utf8")
            files = {str(dummy): digest(dummy)}
            training = dict(epochs=30)
            config = dict(training=training, seeds=[17, 29, 43], readiness="PASS",
                          owner_approval="SIMULATION", model="E", commit="a"*40,
                          artifacts=files, training_sha256=config_hash(training))
            events = set()

            def monitor(seed, epoch):
                self.assertNotIn((seed, epoch), events)
                events.add((seed, epoch))
                return stats(424), files

            def scorer(seed, epoch):
                return stats()

            output = root / "experiment"
            # The decision tests separately exercise all 2,000 real bootstrap replicates.
            from src.model_competition.evaluation_report import weights

            def small(labels, seed, replicates=8):
                return weights(labels, seed, replicates)

            with patch("src.model_competition.selection.weights", small):
                with self.assertRaises(InterruptedError):
                    run_formal(config, output, monitor, unittest.mock.Mock(side_effect=InterruptedError))
                self.assertEqual(len(events), 15)
                result = run_formal(config, output, monitor, scorer)
                self.assertEqual(len(events), 60)
                # Neighbor review adds epoch 4; identical scores prefer the earliest.
                self.assertEqual(result["decision"]["keep"], ["4"])
                self.assertEqual(result["reviewed"], [4, 6])
                self.assertFalse(result["test_authorized"])
                dummy.write_text("corrupt", encoding="utf8")
                with self.assertRaises(ValueError):
                    run_formal(config, output, monitor, scorer)
