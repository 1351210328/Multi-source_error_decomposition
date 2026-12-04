"""Observe one production attempt and audit it after successful termination.

Never generates, restarts, deletes or modifies datasets. Receipt counts are only
progress estimates; final correctness is decided by the published audit script.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
from sync_common import (SyncError, file_hash, json_bytes, main_guard, now,
                         reject_symlink_parents, write_exclusive)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_path(value):
    path = Path(value).absolute()
    reject_symlink_parents(path)
    return path.resolve()


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def command_value(command, flag):
    if command.count(flag) != 1:
        raise SyncError("Recorded command must contain exactly one " + flag)
    index = command.index(flag)
    if index + 1 >= len(command) or command[index + 1].startswith("--"):
        raise SyncError("Recorded command has no value for " + flag)
    return command[index + 1]


def validate_run_record(run_record, dataset, source_root, protocol, manifest, code_commit):
    """Bind the observed attempt to the exact intended generator and inputs."""
    start_path = run_record / "start.json"
    reject_symlink_parents(start_path)
    if not start_path.is_file():
        raise SyncError("The selected attempt has no start.json")
    start = read_json(start_path)
    if start.get("git_commit") != code_commit or start.get("release") != str(source_root):
        raise SyncError("Attempt source release or commit differs")
    if start.get("status") != "RUNNING" or not start.get("run_id"):
        raise SyncError("Expected an actual recorded run, not a dry-run")
    command = start.get("command")
    if not isinstance(command, list) or len(command) < 3 or not all(isinstance(v, str) for v in command):
        raise SyncError("Invalid recorded generator command")
    if Path(command[1]).resolve() != source_root / "docs/geu_v5_3_2/production_generator.py":
        raise SyncError("Attempt does not run the frozen production generator")
    expected = {"--output": dataset, "--source-root": source_root,
                "--protocol": protocol, "--manifest": manifest}
    for flag, value in expected.items():
        recorded = Path(command_value(command, flag))
        if not recorded.is_absolute() or recorded.resolve() != value:
            raise SyncError("Attempt targets different " + flag)
    if command.count("--production") != 1 or any(flag in command for flag in ("--models", "--slots", "--start")):
        raise SyncError("Attempt is not complete-manifest formal production")
    configs = start.get("config_sha256", {})
    for path in (protocol, manifest):
        if source_root not in path.parents:
            raise SyncError("Production configuration is outside the source release")
        name = path.relative_to(source_root).as_posix()
        if configs.get(name) != file_hash(path):
            raise SyncError("Recorded configuration checksum differs: " + name)
    return start


def validate_finish(finish, start):
    for key in ("run_id", "git_commit", "release", "config_sha256", "command", "started_at_utc"):
        if finish.get(key) != start.get(key):
            raise SyncError("Finish record belongs to a different attempt: " + key)
    return finish.get("status") == "PASS" and type(finish.get("returncode")) is int and finish["returncode"] == 0


def verify_audit_script(path):
    """Require the executable audit file to be in a checksum-verified release."""
    if path.name != "audit_production_dataset.py" or path.parent.name != "scripts":
        raise SyncError("Expected the published production audit script")
    release = path.parent.parent
    deployment = read_json(release / "DEPLOYMENT_MANIFEST.json")
    records = [row for row in deployment["files"] if row["path"] == "scripts/" + path.name]
    if len(records) != 1 or records[0]["sha256"] != file_hash(path):
        raise SyncError("Audit script differs from its published release")
    return deployment["commit"]


def atomic_status(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".status-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "run-record", "progress-dir", "audit-script", "source-root", "protocol", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.code_commit):
        parser.error("code-commit must be a full lowercase Git SHA")
    for key in ("dataset", "run_record", "progress_dir", "audit_script", "source_root", "protocol", "manifest"):
        setattr(args, key, safe_path(getattr(args, key)))
    if not args.dataset.is_dir() or not args.run_record.is_dir():
        parser.error("Dataset and recorded attempt must already exist")
    if any(overlaps(args.progress_dir, path) for path in
           (args.dataset, args.source_root, args.run_record, args.audit_script.parent.parent)):
        parser.error("Progress directory must be disjoint from data, releases and attempt records")
    if args.progress_dir.exists():
        parser.error("Use a new progress directory; monitor history is never overwritten")
    start = validate_run_record(args.run_record, args.dataset, args.source_root, args.protocol,
                                args.manifest, args.code_commit)
    start_hash = file_hash(args.run_record / "start.json")
    audit_commit = verify_audit_script(args.audit_script)
    manifest = read_json(args.manifest)
    expected = {f"{model['signature']}.{slot}" for model in manifest["models"]
                for slots in model["installations_by_role"].values() for slot in slots}
    if len(expected) != 13000:
        parser.error("Frozen manifest must enumerate 13000 installations")
    args.progress_dir.mkdir(parents=True, exist_ok=False)
    metadata = dict(started_at_utc=now(), dataset=str(args.dataset), run_record=str(args.run_record),
                    code_commit=args.code_commit, audit_commit=audit_commit,
                    audit_script=str(args.audit_script), audit_script_sha256=file_hash(args.audit_script),
                    start_record_sha256=start_hash, interval_seconds=60,
                    generation_modified=False, retries_performed=False,
                    count_scope="Expected installation directories with receipt.json; no NPZ or receipt content validation")
    write_exclusive(args.progress_dir / "monitor_start.json", json_bytes(metadata))

    def emit(status, **extra):
        completed = sum(1 for name in expected if (args.dataset / name / "receipt.json").is_file())
        snapshot = dict(time_utc=now(), status=status, committed_receipt_count=completed,
                        expected_installations=13000, estimated_observations=completed * 7200,
                        counts_are_unverified=True, run_record=str(args.run_record),
                        stdout_bytes=(args.run_record / "stdout.log").stat().st_size
                        if (args.run_record / "stdout.log").exists() else 0,
                        stderr_bytes=(args.run_record / "stderr.log").stat().st_size
                        if (args.run_record / "stderr.log").exists() else 0, **extra)
        with (args.progress_dir / "production_progress.jsonl").open("ab") as stream:
            stream.write((json.dumps(snapshot, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        atomic_status(args.progress_dir / "production_status.json", snapshot)
        print(json.dumps(snapshot, ensure_ascii=False), flush=True)

    try:
        while True:
            finish_path = args.run_record / "finish.json"
            reject_symlink_parents(finish_path)
            if finish_path.exists():
                if file_hash(args.run_record / "start.json") != start_hash:
                    raise SyncError("Start record changed during monitoring")
                # A small exclusive-write record may become visible just before close.
                try:
                    finish = read_json(finish_path)
                except json.JSONDecodeError:
                    time.sleep(1)
                    finish = read_json(finish_path)
                if not validate_finish(finish, start):
                    emit("NEEDS_ATTENTION", production_returncode=finish.get("returncode"),
                         production_status=finish.get("status"), audit_started=False)
                    return 1
                validate_run_record(args.run_record, args.dataset, args.source_root, args.protocol,
                                    args.manifest, args.code_commit)
                verify_audit_script(args.audit_script)
                emit("AUDITING", production_returncode=0)
                command = [sys.executable, str(args.audit_script), "--source-root", str(args.source_root),
                           "--protocol", str(args.protocol), "--manifest", str(args.manifest),
                           "--dataset", str(args.dataset), "--output", str(args.progress_dir / "final_audit"),
                           "--code-commit", args.code_commit]
                environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                with (args.progress_dir / "audit_stdout.log").open("xb") as stdout, (
                        args.progress_dir / "audit_stderr.log").open("xb") as stderr:
                    process = subprocess.Popen(command, env=environment, stdout=stdout, stderr=stderr)
                    while True:
                        try:
                            audit_returncode = process.wait(timeout=60)
                            break
                        except subprocess.TimeoutExpired:
                            emit("AUDITING", production_returncode=0, audit_pid=process.pid,
                                 audit_stdout_bytes=(args.progress_dir / "audit_stdout.log").stat().st_size,
                                 audit_stderr_bytes=(args.progress_dir / "audit_stderr.log").stat().st_size)
                emit("COMPLETE" if audit_returncode == 0 else "NEEDS_ATTENTION",
                     audit_returncode=audit_returncode, final_audit=str(args.progress_dir / "final_audit"))
                return 0 if audit_returncode == 0 else 1
            emit("RUNNING")
            time.sleep(60)
    except BaseException as exc:
        emit("MONITOR_ERROR", error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == "__main__":
    main_guard(lambda: sys.exit(main()))
