"""Launch the unchanged frozen generator from a verified, published release.

Linux production only. This wrapper never changes generation parameters and never
deletes data. A failed attempt remains recorded and requires explicit resumption.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

sys.dont_write_bytecode = True
from sync_common import (SyncError, file_hash, json_bytes, main_guard, now,
                         reject_symlink_parents, relpath, write_exclusive)

PROTOCOL = "configs/generation_parameter_protocol.production_20261202.json"
FROZEN = "configs/generation_parameter_protocol.json"
SHARED_FROZEN = "configs/generation_parameter_protocol.repeat_shared.json"
SHARED_APPROVED = "configs/generation_parameter_protocol.repeat_shared.production.json"
SHARED_FROZEN_HASH = "5034ad705d54cc2a1f393d9e27c9c80132b8a75e065af6f2ed28af58350904a3"
SAMPLER = "docs/geu_v5_2/random_field.py"
ASSETS = "configs/split_manifest_v531.json"
GENERATOR = "docs/geu_v5_3_2/production_generator.py"
THREADS = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def safe_paths(release, output, records):
    paths = []
    for value in (release, output, records):
        path = Path(value).absolute()
        reject_symlink_parents(path)
        if path.is_symlink():
            raise SyncError("Symlink paths are forbidden")
        paths.append(path.resolve())
    release, output, records = paths
    if any(overlaps(a, b) for a, b in ((release, output), (release, records), (output, records))):
        raise SyncError("Release, dataset, and run-record directories must be disjoint")
    return release, output, records


def config_pair(profile):
    return {"legacy": (FROZEN, PROTOCOL), "repeat-shared": (SHARED_FROZEN, SHARED_APPROVED)}[profile]


def verify_release(release, profile="legacy"):
    frozen_path, approved_path = config_pair(profile)
    manifest = json.loads((release / "DEPLOYMENT_MANIFEST.json").read_text(encoding="utf-8"))
    declared = {r["path"]: r for r in manifest["files"]}
    if len(declared) != len(manifest["files"]):
        raise SyncError("Duplicate release paths")
    for name, record in declared.items():
        path = release / relpath(name)
        reject_symlink_parents(path)
        if path.is_symlink() or not path.is_file() or file_hash(path) != record["sha256"]:
            raise SyncError("Release checksum mismatch: " + name)
    actual = {p.relative_to(release).as_posix() for p in release.rglob("*")
              if p.is_file() or p.is_symlink()}
    if actual != set(declared) | {"DEPLOYMENT_MANIFEST.json"}:
        raise SyncError("Undeclared files in immutable release")
    for name in (approved_path, frozen_path, ASSETS, GENERATOR, "scripts/run_recorded.py"):
        if name not in declared:
            raise SyncError("Required file absent from published release: " + name)
    frozen = json.loads((release / frozen_path).read_text(encoding="utf-8"))
    approved = json.loads((release / approved_path).read_text(encoding="utf-8"))
    if approved.get("full_generation_authorized") is not True:
        raise SyncError("Formal production has not been authorized")
    ignored = {"full_generation_authorized", "production_authorization"}
    if {k: v for k, v in approved.items() if k not in ignored} != {
        k: v for k, v in frozen.items() if k not in ignored
    }:
        raise SyncError("Approval copy changed frozen generation content")
    if profile == "repeat-shared":
        if file_hash(release / frozen_path) != SHARED_FROZEN_HASH or frozen["R"].get("repeat_shared_fraction") != 0.3:
            raise SyncError("Incorrect reviewed shared-field configuration")
        if approved.get("production_authorization", {}).get("accepted_sha256") != SHARED_FROZEN_HASH:
            raise SyncError("Authorization does not identify the reviewed configuration")
        if SAMPLER not in declared:
            raise SyncError("Sampler missing from release")
    assets = json.loads((release / ASSETS).read_text(encoding="utf-8"))
    models = assets["models"]
    keys = [(m["signature"], slot) for m in models
            for slots in m["installations_by_role"].values() for slot in slots]
    if len(models) != 65 or len({m["structure"] for m in models}) != 57:
        raise SyncError("Unexpected frozen representative or structure count")
    if len(keys) != 13000 or len(set(keys)) != 13000:
        raise SyncError("Unexpected production installation count")
    inputs = {"git_commit": manifest["commit"], "release": str(release),
            "protocol_sha256": file_hash(release / approved_path),
            "frozen_protocol_sha256": file_hash(release / frozen_path),
            "manifest_sha256": file_hash(release / ASSETS),
            "generator_sha256": file_hash(release / GENERATOR),
            "expected_installations": 13000, "expected_observations": 93600000}

    if profile == "repeat-shared":
        inputs.update(profile=profile, frozen_protocol=frozen_path, approved_protocol=approved_path,
                      repeat_shared_fraction=0.3, sampler_sha256=file_hash(release / SAMPLER))
    return inputs


def check_output(output, expected, resume):
    """Fail before any write when a directory is unrelated or has changed inputs."""
    if not output.exists():
        if resume:
            raise SyncError("Cannot resume a dataset directory that does not exist")
        return
    if not resume:
        raise SyncError("Output already exists; explicit --resume is required")
    identity_path = output / "production_run_identity.json"
    reject_symlink_parents(identity_path)
    if not identity_path.is_file() or identity_path.is_symlink():
        raise SyncError("Existing output has no regular production identity")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if identity.get("inputs") != expected:
        raise SyncError("Cannot resume: production identity differs")


@contextmanager
def production_lock(path):
    """Persistent advisory lock file; only the live owner can run this dataset."""
    if sys.platform != "linux":
        raise SyncError("Production execution requires Linux flock")
    import fcntl
    reject_symlink_parents(path)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SyncError("Another launcher owns this production dataset") from exc
        yield
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--profile", choices=("legacy", "repeat-shared"), default="legacy")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("workers must be between 1 and 64")
    release, output, records = safe_paths(args.release, args.output, args.records)
    frozen_path, approved_path = config_pair(args.profile)
    expected = verify_release(release, args.profile)
    expected["output"] = str(output)
    check_output(output, expected, args.resume)
    command = [sys.executable, str(release / GENERATOR), "--source-root", str(release),
               "--protocol", str(release / approved_path), "--manifest", str(release / ASSETS),
               "--output", str(output), "--workers", str(args.workers), "--production", "--resume"]
    if args.check_only:
        print(json.dumps({"status": "CHECKED_NOT_STARTED", "inputs": expected,
                          "command": command}, ensure_ascii=False, indent=2))
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with production_lock(output.parent / ("." + output.name + ".production.lock")):
        check_output(output, expected, args.resume)
        if not output.exists():
            output.mkdir(exist_ok=False)
            identity = {"schema_version": 1, "inputs": expected, "created_at_utc": now(),
                        "environment": {"python": sys.version, "platform": platform.platform(),
                                        "numpy": importlib.metadata.version("numpy"),
                                        "scipy": importlib.metadata.version("scipy"),
                                        "thread_limits": THREADS},
                        "initial_workers": args.workers,
                        "resume_rule": "Same committed code, configuration, manifest and seeds; no automatic retries"}
            write_exclusive(output / "production_run_identity.json", json_bytes(identity))
        environment = dict(os.environ, **THREADS, PYTHONDONTWRITEBYTECODE="1")
        recorded = [sys.executable, str(release / "scripts/run_recorded.py"), "--release", str(release),
                    "--config", approved_path, "--config", frozen_path, "--config", ASSETS, "--record-directory", str(records), "--", *command]
        result = subprocess.run(recorded, cwd=release, env=environment, check=False)
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main_guard(main)
