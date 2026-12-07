"""Read-only tests for the formal launch boundary. No training or preparation callbacks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.model_competition import preflight as pf
from src.model_competition import full_training
from src.models.ger_v0.data import Production, json_read


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.spec = json_read(pf.FORMAL / "v4_prerequisite_manifest.json")

    def test_config_and_nine_seed_tasks(self):
        queue = pf.task_queue(self.spec)
        self.assertEqual(len(queue), 9)
        self.assertEqual([(r["seed"], r["requires_B_seed"]) for r in queue if r["model"] == "G"],
                         [(17,17), (29,29), (43,43)])
        self.assertEqual(self.spec["launch_authorized"], False)
        self.assertEqual(self.spec["test_authorized"], False)

    def test_config_hash_mismatch(self):
        self.spec["tasks"]["G"]["training"]["hidden"] = 128
        with self.assertRaises(ValueError):
            pf.task_queue(self.spec)

    def test_old_launch_refused_before_io(self):
        for path in (pf.PREPARE_LAUNCH, pf.FORMAL / "plan.json"):
            with self.assertRaisesRegex(ValueError, "formal manifest"):
                pf.gate(path)

    def test_wrong_execution_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / "execution.json"
            pin.write_text('{"execution_commit":"foreign"}')
            self.spec["execution_pin"] = str(pin)
            with self.assertRaisesRegex(ValueError, "execution release"):
                pf.verify_pin(self.spec)

    def test_foreign_output_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.spec["work"] = str(Path(tmp).resolve())
            (Path(tmp) / "stale.pt").touch()
            with self.assertRaisesRegex(ValueError, "Foreign training output"):
                pf.check_outputs(self.spec)

    def test_test_roles_denied_without_opening_data(self):
        data = Production.__new__(Production)
        for role in ("Test-ID", "Test-OOD"):
            with self.assertRaises(KeyError):
                data.records(role)

    def test_b_checkpoint_identity_checked_for_each_g_fold(self):
        from src.model_competition.pilot import FOLDS
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            b = root / "B"
            b.mkdir()
            self.spec["tasks"]["B"]["output"] = str(b)
            self.spec["prerequisites"] = str(root / "pre")
            files = {}
            states = {}
            for seed in self.spec["seeds"]:
                weights = b / str(seed)
                weights.mkdir()
                hashes = {}
                for fold in FOLDS:
                    pre = root / "pre" / fold
                    pre.mkdir(parents=True, exist_ok=True)
                    for name in ("graph_receipt.json","inputs.npz"):
                        (pre / name).write_bytes(fold.encode())
                    path = weights / (fold + ".pt")
                    path.write_bytes(str((seed, fold)).encode())
                    hashes[str(path)] = pf.digest(path)
                    meta = dict(seed=seed, fold=fold, commit=pf.revision(), run_id=self.spec["run_id"],
                                gp_seal=self.spec["seal_sha256"], launch_sha256=pf.digest(pf.LAUNCH),
                                formal_config_sha256=self.spec["tasks"]["B"]["config_sha256"],
                                config=self.spec["tasks"]["B"]["training"],
                                graph_receipt=pf.digest(pre / "graph_receipt.json"), inputs=pf.digest(pre / "inputs.npz"))
                    states[path] = dict(identity=meta, epoch=5)
                files[str(seed)] = hashes
                receipt = b / f"monitor_005_{seed}" / "receipt.json"
                receipt.parent.mkdir()
                receipt.write_text(json.dumps(dict(seed=seed, epoch=5, artifacts=hashes)))
            summary = b / "v1.json"
            summary.write_text(json.dumps(dict(status="V1_COMPLETE", model="B", evaluated=[5],
                 seeds=self.spec["seeds"], decision=dict(keep=["5"]), retained_artifacts={"5":files})))
            config = dict(fallback=str(b), artifacts={p:h for row in files.values() for p,h in row.items()})
            config["artifacts"][str(summary)] = pf.digest(summary)
            with patch.object(pf, "load_state", side_effect=states.__getitem__):
                pf.check_b(config, self.spec)
                meta = states[b / "29" / "shadow0.pt"]["identity"]
                for field, wrong in (("seed",17), ("fold","main"), ("gp_seal","old"), ("graph_receipt","wrong")):
                    with self.subTest(field=field), patch.dict(meta, {field:wrong}), self.assertRaises(ValueError):
                        pf.check_b(config, self.spec)

    def test_dry_run_never_constructs_trainer(self):
        queue = pf.task_queue(self.spec)
        with patch("sys.argv", ["full_training","dry-run","--config",str(pf.LAUNCH)]), \
                patch.object(pf,"gate",return_value=dict(status="PASS", queue=queue)), \
                patch.object(full_training,"FullTraining",side_effect=AssertionError), \
                patch.object(full_training,"run_formal",side_effect=AssertionError), \
                patch("builtins.print") as output:
            full_training.main()
            result = json.loads(output.call_args.args[0])
            self.assertFalse(result["training_started"])
            self.assertEqual(result["queue"], queue)
