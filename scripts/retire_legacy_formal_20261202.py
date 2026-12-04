"""One authorized retirement, limited to the named historical formal dataset on Ubuntu_4k."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

from launch_production import production_lock
from sync_common import file_hash, json_bytes, now, write_exclusive

BASE = Path("/home/ubuntu/robot_research/Multi-source_error_decomposition")
TARGET = BASE / "datasets/generated/ger_v5_3_2_formal_20261202_ce928a52"
IDENTITY = "bb4caf08dbda2c869155d9db3777764cae05e22ec7d96d1c10de1dfbe553f2a3"
PROTOCOL = "ce928a52d19f29ce176fbf6c14510b7c416447b3f4838d427c64c83e1ea9f339"


def inventory(target):
    files = receipts = shards = logical = allocated = 0
    allowed = {"observations.npz", "episodes.npz", "truth.npz"}
    device = target.stat().st_dev
    for directory, dirs, names in os.walk(target, onerror=raise_error):
        parent = Path(directory)
        allocated += parent.stat().st_blocks * 512
        for sub in dirs:
            path = parent / sub
            if path.is_symlink() or path.is_mount():
                raise ValueError("Unexpected link or mounted directory: " + str(path))
        for name in names:
            path = parent / name
            s = path.lstat()
            if not stat.S_ISREG(s.st_mode) or s.st_dev != device:
                raise ValueError("Unexpected filesystem object: " + str(path))
            # A Linux write lease is refused for open files, even for another UID.
            with path.open("rb") as f:
                fcntl.fcntl(f, fcntl.F_SETLEASE, fcntl.F_WRLCK)
                fcntl.fcntl(f, fcntl.F_SETLEASE, fcntl.F_UNLCK)
            files += 1
            receipts += name == "receipt.json"
            shards += name in allowed
            logical += s.st_size
            allocated += s.st_blocks * 512
    return dict(files=files, installations=receipts, npz_files=shards, logical_bytes=logical,
                allocated_bytes_including_directories=allocated, files_checked_for_open_handles=files)


def raise_error(exc):
    raise exc


def idle(target):
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args = (p / "cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if any(os.fsencode(target) in a for a in args):
            raise RuntimeError("Active process references old dataset: " + p.name)
    result = subprocess.run(["lsof", "-nP", "+D", str(target)], capture_output=True, text=True)
    if result.stdout.strip() or result.returncode != 1:
        raise RuntimeError("Open dataset handles or lsof failure: " + (result.stdout+result.stderr)[:1000])
    return dict(process_arguments="no references", old_launcher_lock="held", lsof_returncode=result.returncode,
                lsof_stderr=result.stderr[:2000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True, type=Path)
    args = parser.parse_args()
    reports = args.report_dir.resolve(strict=True)
    if BASE / "reports" not in reports.parents:
        raise ValueError("Cleanup evidence must be outside the dataset in project reports")
    pilot = json.loads((reports / "pilot_validation.json").read_bytes())
    preflight = json.loads((reports / "launcher_check_summary.json").read_bytes())
    if (pilot["status"] != "PASS" or not pilot["pilot"] or pilot["episode_checks"] != 78
            or preflight["status"] != "CHECKED_NOT_STARTED"
            or preflight["inputs"]["protocol_sha256"] != pilot["fingerprint"]["protocol_sha256"]
            or preflight["inputs"]["repeat_shared_fraction"] != 0.3):
        raise ValueError("Missing required pilot and preflight evidence")
    release = Path(__file__).resolve().parents[1]
    if (pilot["release"] != str(release) or preflight["inputs"]["release"] != str(release)
            or pilot["request"]["repeat_shared_fraction"] != 0.3
            or preflight["inputs"]["sampler_sha256"] != pilot["fingerprint"]["sampler_sha256"]):
        raise ValueError("Pilot and preflight do not belong to the deployed shared-field release")
    note = dict(target=str(TARGET), expected_identity_sha256=IDENTITY, checked_utc=now())
    with production_lock(TARGET.parent / ("." + TARGET.name + ".production.lock")):
        if TARGET.resolve() != TARGET or TARGET.is_symlink():
            raise ValueError("Old path is not the exact authorized physical path")
        if not TARGET.exists():
            write_exclusive(reports/"cleanup_result_summary.json", json_bytes(dict(note, status="ALREADY_ABSENT")))
            return
        if not TARGET.is_dir() or TARGET.is_mount():
            raise ValueError("Old path is not an ordinary directory")
        identity = TARGET / "production_run_identity.json"
        def verify_identity():
            if identity.is_symlink() or file_hash(identity) != IDENTITY:
                raise ValueError("Archived identity hash mismatch")
            value = json.loads(identity.read_bytes())
            if value["inputs"]["output"] != str(TARGET) or value["inputs"]["protocol_sha256"] != PROTOCOL:
                raise ValueError("Old identity path/protocol mismatch")
            return value
        ident = verify_identity()
        before = TARGET.stat()
        counts = inventory(TARGET)
        occupancy = idle(TARGET)
        note.update(identity=ident, inventory=counts, occupancy=occupancy, device=before.st_dev, inode=before.st_ino)
        write_exclusive(reports/"cleanup_inventory_summary.json", json_bytes(note))
        verify_identity()
        if not TARGET.samefile(TARGET.resolve(strict=True)) or not os.path.samestat(before, TARGET.lstat()):
            raise ValueError("Old directory changed during checks")
        if not shutil.rmtree.avoids_symlink_attacks:
            raise RuntimeError("Descriptor-relative deletion required")
        shutil.rmtree(TARGET)
        if os.path.lexists(TARGET):
            raise RuntimeError("Authorized directory still present")
        write_exclusive(reports/"cleanup_result_summary.json", json_bytes(dict(note,status="DELETED",ended_utc=now())))


if __name__ == "__main__":
    main()
