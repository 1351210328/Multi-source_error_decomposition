"""Matched ANP decisions from synthetic 53-model, 2,120-installation endpoint records."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.model_competition.anp_gate import decide, matched_e
from src.model_competition.pilot import screen, refine
from src.model_competition.training import config_hash, record
from src.models.ger_v0.data import digest


def create(root, config, *, inactive=False, score=1., commit="test"):
    folder = root / config_hash(config)
    folder.mkdir()
    record(folder / "config.json", dict(config=config, seed=17, commit=commit, inputs="train", reference="ref"))
    for epoch in range(config["epochs"] - 2, config["epochs"] + 1):
        end = folder / str(epoch)
        end.mkdir()
        record(end / "main.json", dict(epoch=epoch, losses=dict(kl=.00001 if inactive else 1.,
                                                              loading_rms=.00001 if inactive else 1.)))
        if epoch == config["epochs"]:
            (end / "main.pt").write_bytes(b"synthetic")
            record(end / "report.json", dict(params=100, full_seconds=1., median_latency=[.001]*13))
            np.savez_compressed(end / "full.npz", ids=np.arange(2120), models=np.repeat(np.arange(53), 40),
                                core=np.full((2120, 13, 14), score), system_es=np.full((2120, 13), score))
        record(folder / f"completed_{epoch:03}.json",
               dict(path=end.name, files={p.name: digest(p) for p in end.iterdir()}))


class GateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.f = refine(screen("F")[0])[0]
        self.e = matched_e(self.f)
        self.selection = dict(candidate=self.f, decision=dict(review=[], selected=[config_hash(self.f)]))

    def test_matching_and_promotion(self):
        self.assertEqual(self.f["epochs"], 6)
        self.assertEqual(self.e, refine(screen("E")[0])[0])
        create(self.root, self.f, score=.75)
        self.assertEqual(decide(self.selection, self.root)["missing"], [self.e])
        create(self.root, self.e)
        self.assertEqual(decide(self.selection, self.root)["status"], "promote")

    def test_only_registered_refinement_can_enter_gate(self):
        for config in (screen("F")[0], dict(self.f, epochs=30)):
            with self.assertRaisesRegex(ValueError, "registered ANP"):
                matched_e(config)
        variant = refine(screen("F")[1], overfit=True)[1]
        self.assertEqual(matched_e(variant), refine(screen("E")[1], overfit=True)[1])

    def test_f7_gain_requires_review_at_same_endpoint(self):
        create(self.root, self.f, inactive=True)
        create(self.root, self.e)
        for config in decide(self.selection, self.root)["missing"]:
            self.assertEqual(config["epochs"], 6)
            create(self.root, config, inactive=config["kl_warmup"] == 10, score=.75)
        result = decide(self.selection, self.root)
        self.assertEqual(result["status"], "owner_review_F7")
        self.assertEqual([x["promote"] for x in result["comparisons"]], [False, True, False])
        self.assertTrue(all(len(x["kl_per_dim"]) == 3 for x in result["comparisons"]))

    def test_collapse_needs_f7_even_with_metric_gains(self):
        create(self.root, self.f, inactive=True, score=.5)
        create(self.root, self.e)
        pending = decide(self.selection, self.root)
        self.assertEqual(pending["status"], "pending")
        self.assertEqual([c["kl_warmup"] for c in pending["missing"]], [0, 10])
        for config in pending["missing"]:
            create(self.root, config, inactive=True)
        self.assertEqual(decide(self.selection, self.root)["status"], "exit")

    def test_mismatched_e_blocked(self):
        create(self.root, self.f)
        create(self.root, self.e, commit="changed")
        with self.assertRaisesRegex(ValueError, "provenance"):
            decide(self.selection, self.root)
