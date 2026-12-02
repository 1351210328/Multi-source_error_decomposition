"""Run a command from a verified release and record immutable version/config provenance."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
sys.dont_write_bytecode = True
from sync_common import (SyncError, file_hash, json_bytes, main_guard, now, relpath,
                         reject_symlink_parents, write_exclusive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--config", required=True, action="append", type=Path)
    parser.add_argument("--record-directory", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    reject_symlink_parents(args.release)
    release = args.release.resolve()
    manifest = json.loads((release / "DEPLOYMENT_MANIFEST.json").read_text(encoding="utf-8"))
    declared = {r["path"]: r for r in manifest["files"]}
    if len(declared) != len(manifest["files"]):
        raise SyncError("Duplicate paths in release manifest")
    for rel, record in declared.items():
        path = release / relpath(rel)
        reject_symlink_parents(path)
        if path.is_symlink() or release not in path.resolve().parents or file_hash(path) != record["sha256"]:
            raise SyncError("Release changed since deployment: " + rel)
    configs = {}
    for path in args.config:
        path = (release / path).resolve() if not path.is_absolute() else path.resolve()
        if release not in path.parents:
            raise SyncError("Run configuration must belong to the deployed release")
        rel = path.relative_to(release).as_posix()
        if rel not in declared:
            raise SyncError("Run configuration is not committed")
        configs[rel] = file_hash(path)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SyncError("Supply a command after --")
    if any(any(s in word.lower() for s in ("password", "passphrase", "secret", "token=")) for word in command):
        raise SyncError("Do not pass secrets on a recorded command line")
    record = {"schema_version": 1, "run_id": uuid.uuid4().hex, "git_commit": manifest["commit"],
              "release": str(release), "config_sha256": configs, "command": command,
              "started_at_utc": now(), "status": "DRY_RUN" if args.dry_run else "RUNNING"}
    if args.dry_run:
        print(json.dumps(record, indent=2))
        return
    reject_symlink_parents(args.record_directory)
    directory = args.record_directory.resolve() / record["run_id"]
    if directory == release or release in directory.parents:
        raise SyncError("Runtime records must be outside immutable release")
    directory.mkdir(parents=True, exist_ok=False)
    write_exclusive(directory / "start.json", json_bytes(record))
    try:
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        with (directory / "stdout.log").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
            result = subprocess.run(command, cwd=release, env=environment, stdout=stdout, stderr=stderr, check=False)
        record.update(returncode=result.returncode, status="PASS" if result.returncode == 0 else "FAIL")
    except BaseException as exc:
        record.update(status="ERROR", exception_type=type(exc).__name__)
        raise
    finally:
        record["ended_at_utc"] = now()
        record["logs"] = ["stdout.log", "stderr.log"]
        write_exclusive(directory / "finish.json", json_bytes(record))
    raise SystemExit(record["returncode"])


if __name__ == "__main__":
    main_guard(main)
