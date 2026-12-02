"""One-time migration: expand a manifest-bound archive without overwrites/deletes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from datetime import datetime, timezone

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()

def preserve(archive, manifest, destination, receipt, kind, archive_sha):
    archive, manifest, destination = Path(archive), Path(manifest), Path(destination)
    assert digest(archive) == archive_sha, 'archive hash mismatch'
    if kind == 'github':
        with gzip.open(manifest, 'rt', encoding='utf-8') as f: rows = [json.loads(x) for x in f]
    else:
        rows = json.loads(manifest.read_text(encoding='utf-8'))['files']
    expected = {r['path']: r for r in rows}
    assert len(expected) == len(rows)
    assert not destination.is_symlink()
    destination.mkdir(parents=True, exist_ok=True)
    actual = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            p = PurePosixPath(member.name)
            assert not p.is_absolute() and '..' not in p.parts
            if member.isdir(): continue
            assert member.isfile() and member.name in expected and member.name not in actual
            r = expected[member.name]
            target = destination / member.name
            assert destination.resolve() in target.resolve().parents
            assert not any(x.is_symlink() for x in [target, *target.parents])
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open('xb') as dst:
                    for block in iter(lambda: src.read(4*1024*1024), b''): dst.write(block)
            assert digest(target) == r['sha256'], 'member conflict: ' + member.name
            assert target.stat().st_size == r['size_bytes']
            actual.add(member.name)
    assert actual == set(expected), 'missing archive members'
    result = {'status': 'PASS', 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'destination': str(destination), 'files': len(actual),
              'bytes': sum(r['size_bytes'] for r in rows), 'archive_sha256': archive_sha,
              'manifest_sha256': digest(manifest), 'all_member_sha256_verified': True,
              'overwrites': 0, 'deletions': 0}
    Path(receipt).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('archive', 'manifest', 'destination', 'receipt', 'archive-sha'): p.add_argument('--' + key, required=True)
    p.add_argument('--kind', choices=['github','local'], required=True)
    a = p.parse_args()
    preserve(a.archive, a.manifest, a.destination, a.receipt, a.kind, a.archive_sha)
