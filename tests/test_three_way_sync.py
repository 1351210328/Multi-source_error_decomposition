"""仅使用一次性临时文件的离线三端同步安全性测试；绝不触发数据生成或发起真实 SSH 连接。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sync_common import (SyncError, compare_records, ensure_clean, ensure_published, git_files,
                         load_policy, local_records, policy_reason, relpath, sha256, write_exclusive)
from check_git_payload import check


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy(ROOT)

    def test_source_and_frozen_protocol_allowed(self):
        for path in ("src/geometry/fk.py", "V8/train.py", "V9/model.py", "V10/src/io/contracts.py",
                     "configs/generation_parameter_protocol.json", "docs/geu_v5_3_2/observations.py"):
            self.assertIsNone(policy_reason(path, 100, self.policy))

    def test_server_root_must_reside_on_sdc_project_directory(self):
        # 检验策略强制使用 /mnt/sdc/ubuntu/zbw/ 统一项目目录，严禁退回占用 /home/ubuntu/ 主存储磁盘。
        self.assertEqual(self.policy["server_root"], "/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
        with tempfile.TemporaryDirectory() as tmp:
            bad_policy = Path(tmp) / "bad_policy.json"
            legacy_obj = dict(self.policy, server_root="/home/ubuntu/robot_research/Multi-source_error_decomposition")
            bad_policy.write_text(json.dumps(legacy_obj), encoding="utf-8")
            with self.assertRaises(SyncError):
                load_policy(ROOT, bad_policy)
            escape_obj = dict(self.policy, server_root="/mnt/sdc/ubuntu/zbw/../escape")
            bad_policy.write_text(json.dumps(escape_obj), encoding="utf-8")
            with self.assertRaises(SyncError):
                load_policy(ROOT, bad_policy)

    def test_data_and_secrets_blocked_even_small(self):
        for path in ("V9/results/predictions.npz", "datasets/raw/a.csv", "reports/x.pt",
                     "reports/.env", "configs/private.key", "server_runs/a.json",
                     "reports/axis_accuracy.csv", "src/secrets/a.json"):
            self.assertIsNotNone(policy_reason(path, 10, self.policy), path)

    def test_size_limit_and_exact_asset_allowlist(self):
        self.assertIsNotNone(policy_reason("reports/statistics.csv", 5242881, self.policy))
        self.assertIsNone(policy_reason("docs/geu_v5/evidence/usd_snapshot.json.gz", 100, self.policy))
        self.assertIsNotNone(policy_reason("reports/arbitrary.json.gz", 100, self.policy))

    def test_report_pull_requires_explicit_report_category(self):
        self.assertIsNone(policy_reason("reports/run1/quality_summary.json", 100, self.policy, True))
        for path in ("reports/run1/dump.json", "experiments/run1/quality_summary.json",
                     "reports/run1/observations.json", "reports/run1/metrics.npz"):
            self.assertIsNotNone(policy_reason(path, 100, self.policy, True), path)

    def test_paths_cannot_escape_or_use_windows_drive(self):
        for path in ("../datasets/x", "/tmp/x", "a/../x", "C:/data", "a\\b", "a//b", "./x", "reports/x\n.json"):
            with self.assertRaises(SyncError):
                relpath(path)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a/summary.json"
            self.assertEqual(write_exclusive(path, b"old"), "created")
            self.assertEqual(write_exclusive(path, b"old"), "identical")
            with self.assertRaises(SyncError):
                write_exclusive(path, b"new")
            self.assertEqual(path.read_bytes(), b"old")

    def test_difference_detection(self):
        a = [{"path": "a", "sha256": "1"}, {"path": "b", "sha256": "2"}]
        b = [{"path": "a", "sha256": "9"}, {"path": "c", "sha256": "3"}]
        self.assertEqual(compare_records(a, b), [
            {"path": "a", "status": "different"}, {"path": "b", "status": "missing"},
            {"path": "c", "status": "extra"}])

    def test_symlink_parent_rejected_without_touching_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            try:
                link.symlink_to(real, target_is_directory=True)
            except OSError:
                if os.name != "nt":
                    self.skipTest("Platform does not grant symlink creation")
                # Windows 目录联接（junction）无需管理员提权即可同样检验父目录符号链接逃逸拦截。
                result = subprocess.run(["powershell", "-NoProfile", "-Command",
                    "New-Item -ItemType Junction -Path '" + str(link).replace("'", "''") +
                    "' -Target '" + str(real).replace("'", "''") + "' | Out-Null"], capture_output=True)
                if result.returncode:
                    self.skipTest("Platform does not grant symlink/junction creation")
            with self.assertRaises(SyncError):
                write_exclusive(link / "summary.json", b"data")
            self.assertFalse((real / "summary.json").exists())


class GitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.gitcmd("init", "-q")
        self.gitcmd("config", "user.name", "Sync Test")
        self.gitcmd("config", "user.email", "sync-test@example.invalid")
        self.gitcmd("config", "core.autocrlf", "false")
        (self.root / "configs").mkdir()
        (self.root / "configs/sync_policy.json").write_bytes((ROOT / "configs/sync_policy.json").read_bytes())
        (self.root / "src").mkdir()
        (self.root / "src/code.py").write_bytes(b"print('preserved')\n")
        self.gitcmd("add", "configs/sync_policy.json", "src/code.py")
        self.gitcmd("commit", "-qm", "fixture")

    def tearDown(self):
        self.temp.cleanup()

    def gitcmd(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True).stdout

    def test_git_blob_hash_matches_and_local_change_detected(self):
        files, excluded = git_files(self.root, "HEAD", load_policy(self.root))
        self.assertFalse(excluded)
        self.assertFalse(compare_records(files, local_records(self.root, files)))
        (self.root / "src/code.py").write_bytes(b"print('changed')\n")
        self.assertEqual(compare_records(files, local_records(self.root, files))[0]["status"], "different")
        with self.assertRaises(SyncError):
            ensure_clean(self.root)

    def test_force_added_npz_is_rejected_by_staged_blob_gate(self):
        path = self.root / "src/data.npz"
        path.write_bytes(b"small, but forbidden")
        self.gitcmd("add", "-f", "src/data.npz")
        with self.assertRaises(SyncError):
            check(self.root)
        self.assertTrue(path.exists())

    def test_secret_contents_rejected_despite_safe_extension(self):
        (self.root / "configs/bad.json").write_bytes(b"-----BEGIN " + b"OPENSSH PRIVATE KEY-----\nFAKE TEST FIXTURE\n")
        self.gitcmd("add", "configs/bad.json")
        with self.assertRaises(SyncError):
            check(self.root)

    def test_allowed_staged_code_passes(self):
        (self.root / "src/code.py").write_bytes(b"print('new code')\n")
        self.gitcmd("add", "src/code.py")
        self.assertEqual(check(self.root), 1)

    def test_published_ancestor_is_accepted_without_checkout(self):
        remote = self.root / "remote.git"
        subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
        self.gitcmd("remote", "add", "origin", str(remote))
        first = self.gitcmd("rev-parse", "HEAD").decode().strip()
        self.gitcmd("push", "origin", "HEAD:refs/heads/review/sync")
        (self.root / "src/code.py").write_bytes(b"print('published second')\n")
        self.gitcmd("add", "src/code.py")
        self.gitcmd("commit", "-qm", "second")
        second = self.gitcmd("rev-parse", "HEAD").decode().strip()
        self.gitcmd("push", "origin", "HEAD:refs/heads/review/sync")
        policy = load_policy(self.root)
        policy["repository_url"] = str(remote)
        ensure_published(self.root, first, "review/sync", policy)
        self.assertEqual(self.gitcmd("rev-parse", "HEAD").decode().strip(), second)
        self.gitcmd("checkout", "--detach", first)
        ensure_clean(self.root)
        ensure_published(self.root, first, "review/sync", policy)
        self.assertEqual(self.gitcmd("rev-parse", "HEAD").decode().strip(), first)
        (self.root / "src/code.py").write_bytes(b"print('unpublished side branch')\n")
        self.gitcmd("add", "src/code.py")
        self.gitcmd("commit", "-qm", "not published")
        unpublished = self.gitcmd("rev-parse", "HEAD").decode().strip()
        with self.assertRaisesRegex(SyncError, "not reachable"):
            ensure_published(self.root, unpublished, "review/sync", policy)


class RuntimeRecordTests(unittest.TestCase):
    def test_failed_command_keeps_start_finish_and_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            release = root / "release"
            release.mkdir()
            cfg = b'{"fixture":true}\n'
            (release / "config.json").write_bytes(cfg)
            manifest = {"commit": "1" * 40, "files": [{"path": "config.json", "sha256": sha256(cfg)}]}
            (release / "DEPLOYMENT_MANIFEST.json").write_text(json.dumps(manifest))
            logs = root / "logs"
            command = [sys.executable, str(ROOT / "scripts/run_recorded.py"), "--release", str(release),
                       "--config", "config.json", "--record-directory", str(logs), "--",
                       sys.executable, "-c", "import sys;print('fixture failure');sys.exit(7)"]
            result = subprocess.run(command, capture_output=True)
            self.assertEqual(result.returncode, 7, result.stderr.decode())
            records = list(logs.iterdir())
            self.assertEqual(len(records), 1)
            finish = json.loads((records[0] / "finish.json").read_text(encoding="utf-8"))
            self.assertEqual(finish["status"], "FAIL")
            self.assertEqual(finish["returncode"], 7)
            self.assertEqual(finish["git_commit"], "1" * 40)
            self.assertEqual(finish["config_sha256"]["config.json"], sha256(cfg))
            self.assertTrue((records[0] / "start.json").is_file())
            self.assertIn("fixture failure", (records[0] / "stdout.log").read_text())
            self.assertEqual((release / "config.json").read_bytes(), cfg)


if __name__ == "__main__":
    unittest.main()
