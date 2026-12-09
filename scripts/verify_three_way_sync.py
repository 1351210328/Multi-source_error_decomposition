"""Compare published Git blobs, local source bytes and immutable server release."""
import argparse
import json
from pathlib import Path
from sync_common import (SyncError, commit_sha, compare_records, ensure_published,
    git_files, json_bytes, load_policy, local_records, main_guard, now,
    remote_python, ssh_ready, write_exclusive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--branch", required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--local-only", action="store_true", help="No server check; status is LOCAL_ONLY, not PASS")
    parser.add_argument("--dry-run", action="store_true", help="Read-only check (verification is always read-only)")
    args = parser.parse_args()
    policy = load_policy(args.root)
    sha = commit_sha(args.root, args.commit)
    ensure_published(args.root, sha, args.branch, policy)
    expected, excluded = git_files(args.root, sha, policy)
    local_diff = compare_records(expected, local_records(args.root, expected))
    server_diff, server_manifest_commit = [], None
    if not args.local_only:
        ssh_ready(policy)
        destination = policy["server_root"] + "/code/releases/" + sha
        code = '''import hashlib,json
from pathlib import Path
base=Path(DEST)
assert not any(p.is_symlink() for p in (base,*base.parents)), 'symlink in release path'
m=json.loads((base/'DEPLOYMENT_MANIFEST.json').read_text())
files=[]
for p in base.rglob('*'):
 if p.is_symlink():
  raise RuntimeError('symlink in release')
 if p.is_file() and p.relative_to(base).as_posix()!='DEPLOYMENT_MANIFEST.json':
  files.append({'path':p.relative_to(base).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
print(json.dumps({'commit':m['commit'],'files':files,'declared_files':m['files']}))
'''.replace("DEST", repr(destination))
        actual = json.loads(remote_python(policy, code))
        server_manifest_commit = actual["commit"]
        server_diff = compare_records(expected, actual["files"])
        server_diff += [{**r, "scope": "server manifest"} for r in compare_records(expected, actual["declared_files"])]
        if server_manifest_commit != sha:
            server_diff.append({"path": "DEPLOYMENT_MANIFEST.json", "status": "wrong commit"})
    result = {"status": "FAIL" if local_diff or server_diff else "LOCAL_ONLY" if args.local_only else "PASS",
              "checked_at_utc": now(), "git_commit": sha, "branch": args.branch,
              "server_commit": server_manifest_commit, "selected_count": len(expected),
              "excluded_count": len(excluded), "local_differences": local_diff,
              "server_differences": server_diff,
              "config_sha256": {r["path"]: r["sha256"] for r in expected if r["path"].startswith("configs/")},
              "server_data_modified": False}
    if args.receipt:
        write_exclusive(args.receipt, json_bytes(result))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "FAIL":
        raise SyncError("Three-way content verification failed")


if __name__ == "__main__":
    main_guard(main)
