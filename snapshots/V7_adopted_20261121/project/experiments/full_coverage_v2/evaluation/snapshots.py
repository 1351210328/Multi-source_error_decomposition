from contextlib import contextmanager
from pathlib import Path
import fcntl
import importlib.util
import os
import re
import shutil
import tempfile
from common import HERE, ROOT, atomic, digest, read

@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

def candidate_dir(name):
    if not re.fullmatch('[A-Za-z0-9_-]+',name):raise ValueError('Invalid candidate name')
    return HERE/'candidates'/name

def register(name,model_dir,checkpoint,loader,training_proof=None):
    dest=candidate_dir(name);folder=dest.parent
    loader=(loader or HERE/'default_loader.py').resolve()
    model_dir=model_dir.resolve();checkpoint=checkpoint.resolve()
    files={p.relative_to(model_dir):p for p in sorted(model_dir.rglob('*.py'))}
    if not files:raise ValueError('The candidate snapshot must contain Python source')
    pin={str(k):digest(v) for k,v in files.items()}
    spec={'name':name,'weights_sha256':digest(checkpoint),'python_sources':pin,'loader_sha256':digest(loader),
          'source_directory':str(model_dir),'source_checkpoint':str(checkpoint),
          'training_evidence_sha256':digest(training_proof) if training_proof else None}
    with lock(folder/'registry.lock'):
        if dest.exists():
            if read(dest/'snapshot.json')!=spec:raise ValueError('This identifier is pinned to a different model')
            return verify(name)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage=Path(tmp)/'stage';stage.mkdir()
            for rel,p in files.items():
                target=stage/'code'/rel;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(p,target)
            shutil.copy2(checkpoint,stage/'weights.pt');shutil.copy2(loader,stage/'loader.py')
            if training_proof:shutil.copy2(training_proof,stage/'training_proof.json')
            atomic(stage/'snapshot.json',spec)
            os.rename(stage,dest)
    return verify(name)

def verify(name):
    d=candidate_dir(name);spec=read(d/'snapshot.json')
    if digest(d/'weights.pt')!=spec['weights_sha256'] or digest(d/'loader.py')!=spec['loader_sha256']:
        raise ValueError('Pinned weights or loader changed')
    source={str(p.relative_to(d/'code')):digest(p) for p in (d/'code').rglob('*.py')}
    if spec['python_sources']!=source:raise ValueError('Pinned model code changed')
    if spec['training_evidence_sha256'] and digest(d/'training_proof.json')!=spec['training_evidence_sha256']:
        raise ValueError('Training evidence changed')
    return spec

def load(name):
    verify(name);d=candidate_dir(name)
    spec=importlib.util.spec_from_file_location('pinned_real_loader_'+name,d/'loader.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.load(d/'code',d/'weights.pt')
    return model.cpu().eval()
