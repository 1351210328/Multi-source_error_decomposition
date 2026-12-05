"""Synthetic receipts only. Never invoke training, preprocessing or dataset access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import build_full_training_manifest as launch
from src.model_competition import pilot
from src.model_competition.training import config_hash, record
from src.models.ger_v0.data import digest


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.plan = self.root / "plan.json"
        record(self.plan, dict(model="B"))

    def test_caps_and_strict_improvements(self):
        plateau = [1.] * 30
        middle = [2.] * 20 + [1.] * 10
        tail = [2.] * 29 + [1.]
        self.assertEqual(launch.epoch_cap([plateau], True), 30)
        self.assertEqual(launch.epoch_cap([plateau, middle], True), 60)
        self.assertEqual(launch.epoch_cap([middle, tail], True), 100)
        self.assertEqual(launch.epoch_cap([tail], False), 60)
        with self.assertRaises(ValueError):
            launch.epoch_cap([tail[:-1]], True)

    def test_missing_receipts_and_invalid_owner(self):
        denied = launch.build(self.plan)
        self.assertEqual(denied["readiness"], "BLOCKED")
        self.assertNotIn("approval_sha256", denied)
        with self.assertRaises(PermissionError):
            launch.verify(denied)
        decision = dict(selected=["a"], review=["b", "c"])
        for invalid in (["a", "a"], ["b", "c"], ["a", "d"]):
            with self.assertRaises(ValueError):
                launch.resolve_keys(decision, invalid, 2)
        self.assertEqual(launch.resolve_keys(decision, ["a", "c"], 2)["review"], [])

    def test_attestation_binding_and_g_dependency(self):
        data = self.root / "dataset"
        data.mkdir()
        reference = self.root / "reference.json"
        record(reference, {"fixture": True})
        record(data / "generation_fingerprint.json", {"fixture": True})
        folder = self.root / "B"
        training = dict(pilot.screen("B")[0], epochs=60)

        def reviewed(plan, evidence):
            evidence.pin(reference)
            evidence.pin(data / "generation_fingerprint.json")
            return dict(model=plan["model"], commit=launch.revision(), dataset=str(data),
                        reference=str(reference), prerequisites=str(self.root / "pre"),
                        output=str(folder), training=training, training_sha256=config_hash(training),
                        seeds=[17, 29, 43], artifacts=evidence.artifacts, workers=2)

        with patch.object(launch, "review", reviewed):
            awaiting = launch.build(self.plan)
            self.assertEqual(awaiting["readiness"], "BLOCKED")
            receipt = self.root / "owner.json"
            record(receipt, dict(owner="fixture", rationale="synthetic coverage",
                                 approval_sha256=awaiting["approval_sha256"]))
            approved = launch.build(self.plan, receipt)
            self.assertEqual(approved["readiness"], "PASS")
            launch.verify(approved)
            with self.assertRaises(ValueError):
                launch.verify(dict(approved, workers=4))
        folder.mkdir()
        record(folder / "identity.json", dict(config=approved))
        artifacts = {}
        for seed in launch.SEEDS:
            weights = folder / str(seed)
            weights.mkdir()
            for name in pilot.FOLDS:
                (weights / f"{name}.pt").write_bytes(b"fixture")
                record(weights / f"{name}.json", dict(seed=seed))
            artifacts[str(seed)] = {str(p):digest(p) for p in weights.iterdir()}
            event = folder / f"monitor_005_{seed}"
            event.mkdir()
            record(event / "receipt.json", dict(seed=seed, epoch=5, artifacts=artifacts[str(seed)]))
        record(folder / "v1.json", dict(model="B", status="V1_COMPLETE", seeds=list(launch.SEEDS),
                                         decision=dict(keep=["10","5"]), retained_artifacts={"5":artifacts}))
        target = dict(approved, model="G")
        launch.dependency(launch.Evidence(), folder, training, target)
        self.assertEqual(target["fallback"], str(folder))
        (folder / "29/shadow0.pt").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            launch.dependency(launch.Evidence(), folder, training, target)
        reference.write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            launch.verify(approved)

    def test_manual_front_replays_real_paired_shortlist(self):
        configs = pilot.screen("B")
        for i, cfg in enumerate(configs):
            parent = self.root / config_hash(cfg)
            folder = parent / "epoch_010_abc"
            folder.mkdir(parents=True)
            record(parent / "config.json", dict(commit="diagnostic", seed=17, config=cfg))
            (folder / "main.pt").write_bytes(b"fixture")
            record(folder / "main.json", dict(epoch=10))
            record(folder / "report.json", dict(train_probe=1., median_latency=[1.]*13, params=1))
            core = np.ones((2120, 13, 14))
            core[..., i] = .5
            np.savez_compressed(folder / "full.npz", core=core, ids=np.arange(2120),
                                models=np.repeat(np.arange(53), 40), system_es=np.ones((2120, 13)))
            record(parent / "completed_010.json", dict(path=folder.name,
                                                       files={p.name:digest(p) for p in folder.iterdir()}))
        result = self.root / "result.json"
        decision = launch.shortlist([pilot.endpoint(self.root,c)[0] for c in configs], 2)
        self.assertEqual(len(decision["review"]), 4)
        record(result, dict(decision=decision, next=[]))
        record(self.root / "receipt.json", dict(status="complete", command=["choose"], commit="diagnostic",
                                                result_sha256=digest(result)))
        approval = self.root / "review.json"
        record(approval, dict(owner="fixture", choice_sha256=digest(result), rationale="paired tradeoff",
                              selected=[config_hash(c) for c in configs[:2]]))
        resolved = launch.resolve(result, self.root, approval)
        self.assertEqual(resolved["next"], pilot.refine(configs[0]) + pilot.refine(configs[1]))
        self.assertEqual(resolved["decision"]["review"], [])
        signed = self.root / "resolved.json"
        record(signed, resolved)
        self.assertEqual(launch.stage(launch.Evidence(), signed, self.root, configs, "screen")["next"],
                         resolved["next"])
        approval.write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            launch.stage(launch.Evidence(), signed, self.root, configs, "screen")
