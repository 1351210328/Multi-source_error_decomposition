"""OOF execution with disjoint model scopes and server-only replay receipts."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose
import torch

from src.model_competition.crossfit import estimate
from src.model_competition.panels import partition
from src.models.ger_neural import NeuralCenter
from src.models.ger_probability import Stats
from src.models.ger_v0.data import BUDGETS, digest
from src.models.ger_v0.model import FeatureMoments, Model
from src.models.ger_v0.probability import Kernel

if __package__:
    from .test_ger_set import Synthetic
else:
    from test_ger_set import Synthetic


class OOFData(Synthetic):
    def __init__(self, folder):
        super().__init__(folder)
        self.train = [SimpleNamespace(signature="synthetic", directory=f"synthetic.{i}", role="Train")
                      for i in range(6)]

    def records(self, role):
        if role != "Train":
            raise AssertionError("Non-Train data accessed")
        return self.train


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = OOFData(self.root)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        moments = FeatureMoments()
        moments.add(self.data.grid_data.feature_rows("full"))
        scale = moments.freeze()
        kernel = Kernel(.3, .3, np.repeat([.1, .0001], 3))
        self.base = Model(scale, np.zeros((len(scale.center)+1, 12)), np.ones(6),
                          kernel, kernel, kernel.scale**2, kernel.scale**2)
        self.cuts = {"visible": [.5, .7], "hidden": [3., 4.]}
        scales = {name: kernel.scale * 10 for name in ("G", "E", "Y")}
        self.shadows = []
        for seed in (10, 20, 30):
            torch.manual_seed(seed)
            model = NeuralCenter("B", self.base, scales, {"hidden": 12}).eval()
            self.shadows.append((model, self.base, self.cuts))

    def test_oof_multiprocess_replay_and_immutable_receipt(self):
        d = self.data
        out = self.root / "parallel"
        parallel = estimate(d, d.train, self.shadows, self.base, self.cuts, out, workers=2)
        serial = estimate(d, d.train[::-1], self.shadows, self.base, self.cuts, self.root / "serial")
        self.assertEqual(tuple(parallel), BUDGETS)
        for n in BUDGETS:
            assert_allclose(parallel[n].variance, serial[n].variance, atol=1e-12)
        receipt = json.loads((out / "ledger.json").read_text())
        self.assertEqual(receipt["requests"], 6 * 2 * 13)
        for name, checksum in receipt["sha256"].items():
            self.assertEqual(digest(out / name), checksum)
        rows = list(map(json.loads, (out / "installations.jsonl").read_text().splitlines()))
        self.assertEqual(len({r["directory"] for r in rows}), 6)
        for row in rows:
            train, held = partition(d.train, row["fold"])
            self.assertNotIn(row["directory"], [r.directory for r in train])
            self.assertIn(row["directory"], [r.directory for r in held])
            self.assertEqual(len(row["predictions"]), 26)
        with self.assertRaises(FileExistsError):
            estimate(d, d.train, self.shadows, self.base, self.cuts, out)

    def test_x6b_archive_load_permutation_and_train_boundary(self):
        d = self.data
        invalid = deepcopy(d.train)
        invalid[0].role = "Test"
        with self.assertRaises(ValueError):
            estimate(d, invalid, self.shadows, self.base, self.cuts, self.root / "bad")
        out = self.root / "grouped"
        estimate(d, d.train[:3], self.shadows, self.base, self.cuts, out, mode="X6b",
                 view="native", archive_queries=True, archive_support=True)
        stats = Stats.from_dict(json.loads((out / "stats.json").read_text())["512"])
        self.assertFalse(stats.visible_limits)
        self.assertFalse(stats.feedback[:, 0].any())
        with np.load(out / "oof_00000.npz", allow_pickle=False) as archive:
            for fold in range(2):
                tag = f"f{fold}_n512_"
                q, load = archive[tag + "keys"].T
                labels = archive[tag + "group"]
                self.assertEqual(len(np.unique(labels)), 5)
                for config in np.unique(q):
                    self.assertEqual(len(np.unique(labels[q == config])), 1)
                delta = d.ge[q, load] - archive[tag + "support_ge"]
                assert_allclose(archive[tag + "d"], delta[:, :6] + delta[:, 6:] + d.r[q, 0], atol=1e-10)
                self.assertEqual(archive[tag + "query_ge"].shape, (1032, 12))
