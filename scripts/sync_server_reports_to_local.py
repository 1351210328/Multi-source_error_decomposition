"""Fetch explicit small reports only; reject all data and differing local files."""
import argparse
import json
from pathlib import Path
import tempfile
from sync_common import (SyncError, file_hash, json_bytes, load_policy, main_guard,
    now, policy_reason, relpath, reject_symlink_parents, remote_python, scp, ssh_ready, write_exclusive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--path", action="append", required=True, help="Exact path relative to server project root")
    parser.add_argument("--destination", type=Path, required=True, help="Local report collection directory")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    policy = load_policy(args.root)
    paths = sorted(set(relpath(p) for p in args.path))
    for path in paths:
        reason = policy_reason(path, 0, policy, report=True)
        if reason:
            raise SyncError(path + ": " + reason)
    ssh_ready(policy)
    code = '''import hashlib,json
from pathlib import Path
root=Path(ROOT).resolve()
records=[]
for rel in PATHS:
 p=root/rel
 assert root in p.resolve().parents and p.is_file() and not p.is_symlink(), 'unsafe/missing report'
 assert p.stat().st_size<=MAX_SIZE, 'report exceeds size ceiling'
 records.append({'path':rel,'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
print(json.dumps(records))
'''
    code = (code.replace("ROOT", repr(policy["server_root"]))
            .replace("PATHS", repr(paths)).replace("MAX_SIZE", str(policy["max_file_bytes"])))
    records = json.loads(remote_python(policy, code))
    if {r["path"] for r in records} != set(paths):
        raise SyncError("Remote inventory differs from explicit selection")
    reject_symlink_parents(args.destination)
    destination = args.destination.resolve()
    for record in records:
        reason = policy_reason(record["path"], record["size"], policy, report=True)
        if reason:
            raise SyncError(reason)
        target = destination / record["path"]
        reject_symlink_parents(target)
        if target.is_symlink() or destination not in target.resolve().parents:
            raise SyncError("Local destination path escape")
        if target.exists() and file_hash(target) != record["sha256"]:
            raise SyncError("Local/remote content conflict; choose a new destination: " + str(target))
    print(json.dumps({"selected_reports": records, "destination": str(destination)}, ensure_ascii=False))
    if args.dry_run or not args.apply:
        print("DRY RUN: remote metadata read; no local downloads")
        return
    outcomes = []
    # Fetch into temporary storage first. Only verified bytes enter local report collection.
    with tempfile.TemporaryDirectory(prefix="ger-reports-") as temp:
        downloads = []
        for index, record in enumerate(records):
            downloaded = Path(temp) / str(index)
            scp(policy, policy["server_root"] + "/" + record["path"], str(downloaded), upload=False)
            if downloaded.stat().st_size != record["size"] or file_hash(downloaded) != record["sha256"]:
                raise SyncError("Report changed during transfer: " + record["path"])
            downloads.append((record, downloaded))
        for record, downloaded in downloads:
            status = write_exclusive(destination / record["path"], downloaded.read_bytes())
            outcomes.append({**record, "status": status})
    receipt = {"status": "PASS", "checked_at_utc": now(), "files": outcomes,
               "server_data_downloaded": False, "server_files_modified": False}
    if args.receipt:
        write_exclusive(args.receipt, json_bytes(receipt))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main_guard(main)
