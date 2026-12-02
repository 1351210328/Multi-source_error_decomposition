"""Deploy a published Git commit into a new immutable release; never touch data."""
import argparse
import io
import json
from pathlib import Path
import tarfile
import tempfile
import uuid
from sync_common import (SyncError, blob_contents, commit_sha, compare_records, ensure_clean,
    ensure_published, file_hash, git, git_files, json_bytes, load_policy,
    local_records, main_guard, now, remote_python, scp, sha256, ssh_ready, write_exclusive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--branch", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    policy = load_policy(args.root)
    sha = commit_sha(args.root, args.commit)
    ensure_clean(args.root)
    if sha != commit_sha(args.root):
        raise SyncError("Check out the requested commit before deploying")
    ensure_published(args.root, sha, args.branch, policy)
    files, excluded = git_files(args.root, sha, policy)
    differences = compare_records(files, local_records(args.root, files))
    if differences:
        raise SyncError("Local bytes differ from Git blobs: " + json.dumps(differences[:20]))
    manifest = {"schema_version": 1, "commit": sha, "repository": policy["repository_url"],
                "branch": args.branch, "files": files, "excluded": excluded,
                "policy_sha256": file_hash(args.root / "configs/sync_policy.json")}
    destination = policy["server_root"] + "/code/releases/" + sha
    print(json.dumps({"commit": sha, "selected": len(files), "excluded": len(excluded),
                      "release": destination}, ensure_ascii=False))
    if args.dry_run or not args.apply:
        print("DRY RUN: no server writes")
        return
    ssh_ready(policy)
    # Upload only to an unpredictable new directory. No rsync and no mutable checkout.
    token = uuid.uuid4().hex
    upload_dir = policy["server_root"] + "/code/incoming/" + token
    remote_python(policy, "from pathlib import Path\np=Path(" + repr(upload_dir) + ")\n"
                  "assert not any(s.is_symlink() for s in (p,*p.parents)), 'symlink in incoming path'\n"
                  "p.mkdir(parents=True,exist_ok=False)\n")
    with tempfile.TemporaryDirectory(prefix="ger-release-") as temp:
        archive = Path(temp) / "release.tar"
        blobs = blob_contents(args.root, (r["git_blob"] for r in files))
        with tarfile.open(archive, "w") as tar:
            for record in files:
                data = blobs[record["git_blob"]]
                info = tarfile.TarInfo(record["path"])
                info.size, info.mode, info.mtime = len(data), int(record["mode"], 8) & 0o777, 0
                tar.addfile(info, io.BytesIO(data))
            data = json_bytes(manifest)
            info = tarfile.TarInfo("DEPLOYMENT_MANIFEST.json")
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info, io.BytesIO(data))
        archive_hash = file_hash(archive)
        scp(policy, str(archive), upload_dir + "/release.tar")
    code = '''import hashlib,json,os,tarfile
from pathlib import Path, PurePosixPath
root=Path(ROOT)
archive=Path(UPLOAD)/'release.tar'
assert not any(p.is_symlink() for p in (archive,*archive.parents)), 'symlink in incoming path'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_HASH, 'archive checksum mismatch'
dest=Path(DEST)
assert not any(p.is_symlink() for p in (dest,*dest.parents)), 'symlink in release path'
with tarfile.open(archive) as tf:
    manifest_bytes=tf.extractfile('DEPLOYMENT_MANIFEST.json').read()
assert hashlib.sha256(manifest_bytes).hexdigest()==MANIFEST_HASH, 'manifest checksum mismatch'
expected=json.loads(manifest_bytes)
assert expected['commit']==EXPECTED_COMMIT, 'wrong commit'
def verify(base):
    m=json.loads((base/'DEPLOYMENT_MANIFEST.json').read_text())
    # A branch is a mutable publication reference, not the identity of a release.
    assert {k:v for k,v in m.items() if k!='branch'}=={k:v for k,v in expected.items() if k!='branch'}, 'existing release manifest conflict'
    for r in expected['files']:
        p=base/r['path']
        assert not any(s.is_symlink() for s in (p,*p.parents)), 'symlink in source path'
        assert p.is_file() and not p.is_symlink(), r['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'], r['path']
    actual={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file() or p.is_symlink()}
    assert actual=={r['path'] for r in expected['files']}|{'DEPLOYMENT_MANIFEST.json'}, 'extra release files'
if dest.exists():
    verify(dest)
else:
    staging=Path(UPLOAD)/'unpacked'
    staging.mkdir(exist_ok=False)
    with tarfile.open(archive) as tf:
        for member in tf:
            p=PurePosixPath(member.name)
            assert not p.is_absolute() and '..' not in p.parts and member.isfile(), 'unsafe archive member'
            target=staging/member.name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as out:
                out.write(tf.extractfile(member).read())
            target.chmod(member.mode & 0o755)
    verify(staging)
    dest.parent.mkdir(parents=True,exist_ok=True)
    staging.rename(dest)
    verify(dest)
print(json.dumps({'status':'PASS','commit':expected['commit'],'files':len(expected['files']),'release':str(dest)}))
'''
    for key, value in {"ROOT": policy["server_root"], "UPLOAD": upload_dir, "ARCHIVE_HASH": archive_hash,
                       "DEST": destination, "MANIFEST_HASH": sha256(json_bytes(manifest)),
                       "EXPECTED_COMMIT": sha}.items():
        code = code.replace(key, repr(value))
    result = json.loads(remote_python(policy, code))
    receipt = {**result, "checked_at_utc": now(), "branch": args.branch,
               "excluded_count": len(excluded), "data_directories_touched": False,
               "config_sha256": {r["path"]: r["sha256"] for r in files if r["path"].startswith("configs/")}}
    if args.receipt:
        write_exclusive(args.receipt, json_bytes(receipt))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main_guard(main)
