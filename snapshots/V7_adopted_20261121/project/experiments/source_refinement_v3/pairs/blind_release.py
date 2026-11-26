"""Record the first formal data access after the model decision and native population are sealed."""
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release(stage, code_dir, decision, decision_path):
    pair_root = stage / 'pairs'
    population = pair_root / 'population_blind.json'
    if not population.is_file():
        raise PermissionError('The independently generated population is still open')
    directory = code_dir.resolve()
    source_files = decision.get('code_files_sha256', {})
    if not isinstance(source_files, dict) or not source_files:
        raise ValueError('Expected a relative-source-path/checksum mapping')
    for name, expected in source_files.items():
        p = (directory / name).resolve()
        if not p.is_relative_to(directory) or not p.is_file() or sha256(p) != expected:
            raise PermissionError('Frozen model source differed: '+name)
    independent = {
        str(p.relative_to(directory)): sha256(p)
        for p in sorted(directory.rglob('*.py'))
        if p.is_file()
    }
    if not independent:
        raise PermissionError('The released model has no Python implementation')
    record = {
        'decision_sha256': sha256(decision_path),
        'checkpoint_sha256': decision['checkpoint_sha256'],
        'model_source_sha256': independent,
        'population_sha256': sha256(population)
    }
    folder = pair_root / 'audit'
    access = folder / 'first_blind_access.json'
    if not access.exists():
        stamped = dict(record, released_utc=datetime.now(timezone.utc).isoformat(), release_pid=os.getpid())
        with tempfile.NamedTemporaryFile(mode='w', dir=folder, prefix='.gate.', delete=False) as fp:
            json.dump(stamped, fp, indent=2, sort_keys=True)
            fp.write('\n')
            tmp = Path(fp.name)
        try:
            try:
                os.link(tmp, access)
            except FileExistsError:
                pass
        finally:
            tmp.unlink()
    saved = json.loads(access.read_bytes())
    if any(saved[key] != val for key, val in record.items()):
        raise PermissionError('Released model, decision, or physical population differs from the first blind access')
    return record['decision_sha256']

