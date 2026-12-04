"""Monitor target safety tests; no subprocesses or generated robot data."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from monitor_production import SyncError, validate_finish, validate_run_record
from sync_common import file_hash


class MonitorSafety(unittest.TestCase):
    def fixture(self, root):
        release, dataset, record = root / "release", root / "dataset", root / "record"
        for path in (release / "configs", dataset, record):
            path.mkdir(parents=True)
        protocol, manifest = release / "configs/protocol.json", release / "configs/manifest.json"
        protocol.write_text("{}", encoding="utf-8")
        manifest.write_text("{}", encoding="utf-8")
        commit = "a" * 40
        start = dict(run_id="attempt", status="RUNNING", started_at_utc="2026-12-02T00:00:00Z",
                     release=str(release), git_commit=commit,
                     config_sha256={"configs/protocol.json": file_hash(protocol), "configs/manifest.json": file_hash(manifest)},
                     command=[sys.executable, str(release / "docs/geu_v5_3_2/production_generator.py"),
                              "--source-root", str(release), "--output", str(dataset), "--protocol", str(protocol),
                              "--manifest", str(manifest), "--workers", "48", "--production", "--resume"])
        return (record, dataset, release, protocol, manifest, commit), start

    def test_missing_record_and_wrong_dataset_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            args, start = self.fixture(Path(folder).resolve())
            with self.assertRaises(SyncError):
                validate_run_record(*args)
            (args[0] / "start.json").write_text(json.dumps(start), encoding="utf-8")
            self.assertEqual(validate_run_record(*args), start)
            changed = list(args)
            changed[1] = Path(folder).resolve() / "unrelated-data"
            with self.assertRaisesRegex(SyncError, "different --output"):
                validate_run_record(*changed)

    def test_changed_config_or_duplicate_target_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            args, start = self.fixture(Path(folder).resolve())
            start["command"] += ["--output", str(args[1])]
            (args[0] / "start.json").write_text(json.dumps(start), encoding="utf-8")
            with self.assertRaisesRegex(SyncError, "exactly one --output"):
                validate_run_record(*args)
            start["command"] = start["command"][:-2]
            (args[0] / "start.json").write_text(json.dumps(start), encoding="utf-8")
            args[3].write_text('{"changed": true}', encoding="utf-8")
            with self.assertRaisesRegex(SyncError, "checksum differs"):
                validate_run_record(*args)

    def test_finish_must_match_attempt_and_success(self):
        with tempfile.TemporaryDirectory() as folder:
            _, start = self.fixture(Path(folder).resolve())
            finish = dict(start, status="PASS", returncode=0)
            self.assertTrue(validate_finish(finish, start))
            self.assertFalse(validate_finish(dict(finish, status="FAIL", returncode=1), start))
            with self.assertRaises(SyncError):
                validate_finish(dict(finish, run_id="other-attempt"), start)


if __name__ == "__main__":
    unittest.main()
