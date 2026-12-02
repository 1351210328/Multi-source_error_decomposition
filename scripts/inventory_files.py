"""Read-only, streaming SHA-256 inventory; never follows directory symlinks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

SKIP = {'.git', '__pycache__', '.research_venv', '.venv', 'node_modules'}

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def category(p):
    s = p.as_posix().lower()
    if p.suffix.lower() in {'.py', '.sh', '.ps1', '.cpp', '.h', '.m'}: return 'code'
    if p.suffix.lower() in {'.md', '.rst', '.pdf', '.docx', '.pptx'}: return 'documentation'
    if p.suffix.lower() in {'.npz', '.npy', '.h5', '.hdf5', '.parquet', '.pt', '.pth', '.ckpt', '.usd', '.usda', '.usdc'}: return 'data_asset_checkpoint'
    if any(x in s for x in ('/raw/', '/datasets/', '/数据集/')): return 'data'
    if 'config' in s or 'protocol' in s or 'manifest' in s: return 'configuration'
    if p.suffix.lower() in {'.zip', '.gz', '.tar', '.7z'}: return 'archive'
    if p.suffix.lower() in {'.csv', '.json', '.jsonl', '.log', '.txt'}: return 'result_or_metadata'
    return 'other'

def record(item):
    label, root, p = item
    r = {'root': label, 'path': p.relative_to(root).as_posix(), 'absolute_path': str(p),
         'file_type': ''.join(p.suffixes), 'category': category(p)}
    version = re.search(r'(?:ge[ur]_v[\d_.]+|v[89])', str(p), re.I)
    r['version'] = version.group(0) if version else 'unversioned'
    try:
        st = p.lstat()
        r.update(size_bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                 mtime_utc=datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat())
        if p.is_symlink():
            r.update(kind='symlink', link_target=os.readlink(p), sha256=None)
        else:
            r.update(kind='file', sha256=digest(p))
            after = p.stat()
            if (st.st_size, st.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                r['error'] = 'CHANGED_DURING_HASH'
    except OSError as e:
        r['error'] = str(e)
    return r

def scan(roots, output, workers=4):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    entries, skipped = [], []
    for label, rootstr in roots.items():
        root = Path(rootstr)
        for parent, dirs, files in os.walk(root, followlinks=False):
            for name in list(dirs):
                p = Path(parent) / name
                if name in SKIP:
                    skipped.append(str(p)); dirs.remove(name)
                elif p.is_symlink():
                    entries.append((label, root, p)); dirs.remove(name)
            for name in files:
                p = Path(parent) / name
                if p.resolve() != output.resolve(): entries.append((label, root, p))
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'roots': roots,
               'excluded_dependency_directories': skipped, 'files': 0, 'bytes': 0,
               'errors': [], 'by_root': {}}
    with output.open('x', encoding='utf-8', newline='\n') as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(record, entries):
            stream.write(json.dumps(r, ensure_ascii=False) + '\n')
            summary['files'] += 1
            summary['bytes'] += r.get('size_bytes', 0)
            counts = summary['by_root'].setdefault(r['root'], {'files': 0, 'bytes': 0})
            counts['files'] += 1; counts['bytes'] += r.get('size_bytes', 0)
            if r.get('error'): summary['errors'].append(r)
    summary['inventory_sha256'] = digest(output)
    output.with_suffix('.summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))

def verify(before, output):
    counts = {'checked': 0, 'unchanged': 0, 'missing': [], 'changed': [], 'errors': []}
    with open(before, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    def check(r):
        p = Path(r['absolute_path'])
        if not p.exists() and not p.is_symlink(): return 'missing', r['absolute_path']
        try:
            same = os.readlink(p) == r['link_target'] if r['kind'] == 'symlink' else digest(p) == r['sha256']
            return ('unchanged' if same else 'changed'), r['absolute_path']
        except OSError as e: return 'errors', [r['absolute_path'], str(e)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for status, value in pool.map(check, rows):
            counts['checked'] += 1
            if status == 'unchanged': counts[status] += 1
            else: counts[status].append(value)
    Path(output).write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(counts, ensure_ascii=False))
    return 0 if not any(counts[k] for k in ('missing', 'changed', 'errors')) else 1

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots-json'); ap.add_argument('--output', required=True)
    ap.add_argument('--verify'); ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    if args.verify: raise SystemExit(verify(args.verify, args.output))
    scan(json.loads(Path(args.roots_json).read_text()), args.output, args.workers)
