"""Synthetic receipts only. Never invoke training, preprocessing or dataset access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import build_full_training_manifest as launch
from scripts import summarize_neural_readiness as snapshot
from src.model_competition import pilot
from src.model_competition.training import config_hash, record
from src.models.ger_v0.data import digest, json_read


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.plan = self.root / "plan.json"
        record(self.plan, dict(model="B"))

    def test_fixed_cap_and_diagnostic_scope(self):
        protocol = json_read(pilot.CONFIG)
        self.assertEqual(launch.epoch_cap([[1.] * 6], protocol), 60)
        self.assertEqual(launch.epoch_cap([[2.] * 5 + [1.]], protocol), 60)
        for curve in ([1.] * 5, [1.] * 30, [1.] * 5 + [np.nan]):
            with self.assertRaises(ValueError):
                launch.epoch_cap([curve], protocol)
        for key, value in dict(pilot=848, monitor=212, validation=424, screen_epochs=10,
                               refine_epochs=30, loo_per_model=4, formal_probe=212, formal_epoch_cap=30).items():
            with self.assertRaises(ValueError):
                launch.check_scope(dict(protocol, **{key:value}))

    def test_preflight_matches_unsigned_review_and_defers_g_dependency(self):
        path = self.root / "cohort.json"
        record(path, dict(model="B", dataset=str(self.root / "data"),
                          work=str(self.root / "work"), run=str(self.root / "pilot")))
        configs = {k:dict(pilot.screen(k)[0], epochs=60) for k in "BEG"}
        with patch.object(launch, "review_trials", return_value=configs):
            schedule = launch.preflight(path)
            self.assertFalse(schedule["launch_authorized"])
            self.assertFalse(schedule["test_authorized"])
            self.assertEqual(set(schedule["tasks"]), set(configs))
            for kind in "BE":
                review = launch.build(path, model=kind)
                self.assertEqual(review["readiness"], "BLOCKED")
                self.assertEqual(review["approval_sha256"], schedule["tasks"][kind]["approval_sha256"])
                self.assertEqual(review["review"]["model"], kind)
            self.assertNotIn("approval_sha256", schedule["tasks"]["G"])
            for kind in "GF":
                self.assertNotIn("approval_sha256", launch.build(path, model=kind))
            (self.root / "work" / "G").mkdir(parents=True)
            with self.assertRaises(ValueError):
                launch.preflight(path)

    def test_resolved_csv_preserves_raw_review_and_checks_approval(self):
        paths = {}
        rows = []
        for stage, chosen in (("screen", ["a", "b"]), ("refine", ["c"])):
            folder = self.root / stage
            folder.mkdir()
            original = folder / "original.json"
            approval = folder / "approval.json"
            record(original, dict(review=chosen))
            record(approval, dict(selected=chosen))
            result = folder / "result.json"
            paths[stage] = str(result.relative_to(self.root))
            record(result, dict(decision=dict(selected=chosen, review=[],
                                              evidence=[dict(scores=dict.fromkeys(chosen))]),
                                resolution=dict(original=str(original), approval=str(approval))))
            record(folder / "receipt.json", dict(status="complete", result_sha256=digest(result),
                                                 original_sha256=digest(original), approval_sha256=digest(approval)))
            rows.extend(dict(config_sha256=key, decision="review", stage=stage, model="E") for key in chosen)
        plan = dict(run=str(self.root), choices={"E":paths})
        with patch.object(snapshot, "MODELS", "E"):
            snapshot.resolved_choices(self.root, rows, plan)
            self.assertTrue(all(r["decision"] == "review" and r["resolved_decision"] == "selected" for r in rows))
            approval.write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                snapshot.resolved_choices(self.root, rows, plan)

    def test_loo_requires_both_stratified_panels(self):
        protocol = json_read(pilot.CONFIG)
        chosen = dict(candidate=dict(model="B"), checkpoint=str(self.root))
        hashes = {}
        for name in [f"{fold}.{ext}" for fold in pilot.FOLDS for ext in ("pt", "json")] + ["X6b/stats.json"]:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"fixture")
            hashes[name] = digest(path)
        for left, right in ((53, 53), (212, 212), (53, 52), (52, 53)):
            location = self.root / f"loo_{left}_{right}"
            location.mkdir()
            (location / "paired.npz").write_bytes(b"fixture")
            path = location / "result.json"
            record(path, dict(model="B", budgets=protocol["budgets"], checkpoints=hashes, loo_per_model=1,
                              methods=["five_fold", "leave_one_command_out"],
                              paired_sha256=digest(location / "paired.npz"),
                              Train=dict(installations=left), Validation=dict(installations=right)))
            record(location / "receipt.json", dict(protocol=digest(pilot.CONFIG), status="complete",
                                                    selection=digest(self.plan), result_sha256=digest(path)))
            if left == right == 53:
                launch.check_loo(launch.Evidence(), path, self.plan, chosen, protocol)
            else:
                with self.assertRaises(ValueError):
                    launch.check_loo(launch.Evidence(), path, self.plan, chosen, protocol)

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
            self.assertEqual(cfg["epochs"], 3)
            folder = parent / "epoch_003_abc"
            folder.mkdir(parents=True)
            record(parent / "config.json", dict(commit="diagnostic", seed=17, config=cfg))
            (folder / "main.pt").write_bytes(b"fixture")
            record(folder / "main.json", dict(epoch=3))
            record(folder / "report.json", dict(train_probe=1., median_latency=[1.]*13, params=1))
            core = np.ones((2120, 13, 14))
            core[..., i] = .5
            np.savez_compressed(folder / "full.npz", core=core, ids=np.arange(2120),
                                models=np.repeat(np.arange(53), 40), system_es=np.ones((2120, 13)))
            record(parent / "completed_003.json", dict(path=folder.name,
                                                       files={p.name:digest(p) for p in folder.iterdir()}))
        result = self.root / "result.json"
        decision = launch.shortlist([pilot.endpoint(self.root,c)[0] for c in configs], 2)
        self.assertEqual(len(decision["review"]), 4)
        record(result, dict(decision=decision, next=[]))
        record(self.root / "receipt.json", dict(status="complete", command=["choose"], commit="diagnostic",
                                                seed=17, fingerprint="fixture",
                                                protocol=digest(pilot.CONFIG), result_sha256=digest(result)))
        approval = self.root / "review.json"
        record(approval, dict(owner="fixture", choice_sha256=digest(result), rationale="paired tradeoff",
                              selected=[config_hash(c) for c in configs[:2]]))
        resolved = launch.resolve(result, self.root, approval)
        self.assertEqual(resolved["next"], pilot.refine(configs[0]) + pilot.refine(configs[1]))
        self.assertEqual({c["epochs"] for c in resolved["next"]}, {6})
        self.assertEqual(resolved["decision"]["review"], [])
        signed = self.root / "manual/result.json"
        signed.parent.mkdir()
        launch.publish_resolution(result, signed, resolved)
        receipt = json_read(signed.parent / "receipt.json")
        self.assertEqual(receipt["result_sha256"], digest(signed))
        self.assertEqual(receipt["commit"], "diagnostic")
        with self.assertRaises(FileExistsError):
            launch.publish_resolution(result, signed, resolved)
        self.assertEqual(launch.stage(launch.Evidence(), signed, self.root, configs, "screen")["next"],
                         resolved["next"])
        approval.write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            launch.stage(launch.Evidence(), signed, self.root, configs, "screen")
