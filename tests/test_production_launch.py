"""Safety regression tests; no robot generation or dataset writes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from launch_production import (SyncError, check_output, production_lock, safe_paths)


class LaunchSafety(unittest.TestCase):
    def test_code_and_data_paths_cannot_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for output, logs in ((root / "release/data", root / "logs"),
                                 (root, root / "logs"),
                                 (root / "data", root / "data/logs")):
                with self.assertRaises(SyncError):
                    safe_paths(root / "release", output, logs)
            safe_paths(root / "release", root / "data", root / "logs")

    def test_existing_unidentified_data_never_adopted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            old = path / "historical.npz"
            old.write_bytes(b"precious historical bytes")
            for resume in (False, True):
                with self.assertRaises(SyncError):
                    check_output(path, {"git_commit": "abc"}, resume)
            self.assertEqual(old.read_bytes(), b"precious historical bytes")

    def test_changed_release_or_protocol_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            expected = {"git_commit": "abc", "protocol_sha256": "one"}
            (path / "production_run_identity.json").write_text(json.dumps({"inputs": expected}), encoding="utf-8")
            check_output(path, expected, True)
            for changed in ({**expected, "git_commit": "def"}, {**expected, "protocol_sha256": "two"}):
                with self.assertRaises(SyncError):
                    check_output(path, changed, True)

    @unittest.skipUnless(sys.platform == "linux", "Linux flock must be tested on the server")
    def test_duplicate_launcher_lock_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".run.lock"
            with production_lock(path):
                with self.assertRaises(SyncError):
                    with production_lock(path):
                        self.fail("A second launcher acquired the lock")
            with production_lock(path):
                pass


if __name__ == "__main__":
    unittest.main()
