"""Post-release verification against committed real predictions. No outcome or training method can be selected here."""
import argparse
import fcntl
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FORMAL=ROOT/'evaluation/locked_final'
POINTER=ROOT/'deployment/selected.json'
REG=HERE/'registration.json'
CELLS=list(itertools.product(('UR5','R2700','R3100','R3330'),(8,16,32,64),(17,29,41,53,67)))
SOURCES=('installation','joint','payload','unknown')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)

def design():
    return dict(purpose='Release equivalence only; no loss calculation, no ranking, no model update.',
                requires=['evaluation/locked_final/finished.json','deployment/selected.json'],
                cases=CELLS,source_sha256=sha(Path(__file__)),frozen_adapter_sha256=sha(ROOT/'evaluation/v003/real_data.py'),
                raw_projection_sha256=sha(ROOT/'evaluation/v001/real_data.py'),
                algorithm='Use same frozen support and query IDs, normal standalone deployment API, canonical support order. Require all total and four-source components identical and all public completion fields equal.',
                error_rule='Any mismatch is a verification failure. No tolerance-based success and no replacement endpoint.')

def register():
    obj=json.loads(json.dumps(design()))
    if REG.exists():
        if read(REG)!=obj:raise RuntimeError('Release verification design changed')
    else:
        with REG.open('x') as f:json.dump(obj,f,indent=2)

def portable(package):
    spec=importlib.util.spec_from_file_location('standalone_prediction_entrypoint',package/'predict.py')
    entry=importlib.util.module_from_spec(spec)
    # A fresh script only imports the exported package's own absolute sibling.
    if 'observability' in sys.modules:raise RuntimeError('Conflicting standalone observability module')
    sys.path.insert(0,str(package))
    try:
        spec.loader.exec_module(entry)
    finally:
        sys.path.pop(0)
    return entry.FrozenScenePredictor(package/'best.pt',package/'code')

def pair(value):
    return value['position_mean_mm']+value['orientation_rotvec_deg']

def verify_unit(folder,receipt_sha,model,robot,budget,seed,raw,registry):
    prefix=f'{robot}_n{budget}_s{seed}';d=folder/'jobs'/prefix
    commit=read(d/'commit.json')
    assert (commit['robot'],commit['budget'],commit['seed'])==(robot,budget,seed)
    assert commit['receipt_sha256']==receipt_sha
    assert set(commit['sha256'])=={'results.npz','completion.json'}
    for name,h in commit['sha256'].items():
        if sha(d/name)!=h:raise ValueError('Changed score record: '+prefix)
    with np.load(d/'results.npz') as a:
        support=a['support'].tolist();query=a['ids'].tolist()
        expected_total=a['total'];expected_parts=a['parts']
    assert support==registry[robot]['support_order'][str(seed)][:budget]
    assert query==registry[robot]['partitions']['test' if folder==FORMAL else 'development']
    # The adapter projects query commands and declared conditions; all query outcomes stay out of inputs.
    from real_data import task_input
    inputs=task_input(robot,support,query,raw[robot])
    assert all('total_position_error_mm' not in r for r in inputs['query'])
    published=model.predict(inputs)
    assert published['output_frame']==inputs['scene']['coordinate_system']['output_frame']
    rows=published['query']
    assert [r['query_index'] for r in rows]==list(range(len(query)))
    assert [r['load_group'] for r in rows]==[u['load_group'] for u in inputs['query']]
    total=np.array([pair(r['total']) for r in rows],dtype=np.float64)
    parts=np.array([[pair(r['contributions'][k]) for k in SOURCES] for r in rows],dtype=np.float64)
    # Cast the committed float32 values exactly into the public JSON representation.
    cells={}
    for label,old,new in [('total',expected_total,total),('parts',expected_parts,parts)]:
        original=np.ascontiguousarray(old,dtype=np.float64)
        assert original.shape==new.shape and np.isfinite(new).all()
        if not np.array_equal(original.view(np.uint64),new.view(np.uint64)):
            raise ValueError(f'Deployment mismatch at {prefix}/{label}: {np.abs(original-new).max()}')
        cells[label]=int(new.size)
    if published['completion']!=read(d/'completion.json'):
        raise ValueError('Published completion differs at '+prefix)
    return dict(robot=robot,budget=budget,support_seed=seed,query_records=len(query),exact_scalars=cells,
                public_completion_equal=True,job_commit_sha256=sha(d/'commit.json'))

def inspect(package,folder,out,formal):
    sys.path[:0]=[str(ROOT/'evaluation/v003'),str(ROOT)]
    from real_data import read_records,frozen_manifest
    from audit.training_partitions import verify_completed
    rec=read(folder/'receipt.json');end=read(folder/'finished.json');rs=sha(folder/'receipt.json')
    assert end['receipt_sha256']==rs and end['run']==rec['run']
    assert rec['split']==end['split']==('test' if formal else 'development')
    for name,h in end['result_sha256'].items():
        assert sha(folder/name)==h
    br=read(package/'provenance.json');bundle=read(package/'manifest.json')
    run=rec['run']
    assert run==bundle['run']==br['run']
    for name,h in bundle['files'].items():
        assert sha(package/name)==h
    audit=verify_completed(ROOT/'runs'/run)
    assert br['training_audit']==audit==rec['training_lineage_audit']['proof']
    assert br['weights_sha256']==audit['weights_sha256']['best.pt']==sha(package/'best.pt')
    if formal:
        link=read(POINTER)
        assert (link['run'],Path(link['directory']).resolve())==(run,package.resolve())
        assert link['manifest_sha256']==sha(package/'manifest.json')
        master=ROOT/'experiments/final_protocol_v1/selected.json'
        assert sha(master)==link['selection_sha256']==rec['matched_controls']['selection_sha256']
        assert read(master)['audit']==audit
    cases=list(itertools.product(rec['robots'],rec['budgets'],rec['seeds']))
    assert len(cases)==end['jobs'] and (not formal or set(cases)==set(CELLS))
    model=portable(package)
    raw=read_records();registry=frozen_manifest()
    signature=dict(receipt_sha256=rs,package_sha256=sha(package/'manifest.json'),
                   design_sha256=sha(REG) if formal else None,final_scores_sha256=sha(folder/'finished.json'))
    all_records=[]
    for robot,n,s in cases:
        rowfile=out/'cells'/f'{robot}_n{n}_s{s}.json'
        job=folder/'jobs'/f'{robot}_n{n}_s{s}'/'commit.json'
        if rowfile.exists():
            row=read(rowfile)
            assert row['context']==signature and row['result']['job_commit_sha256']==sha(job)
            committed=read(job)
            assert committed['receipt_sha256']==rs
            for file,h in committed['sha256'].items():
                assert sha(job.parent/file)==h
        else:
            result=verify_unit(folder,rs,model,robot,n,s,raw,registry)
            row={'context':signature,'result':result};atomic(rowfile,row)
        all_records.append(row)
    report=dict(signature=signature,split=rec['split'],run=run,verified_cells=len(all_records),
                verified_total_scalars=sum(r['result']['exact_scalars']['total'] for r in all_records),
                verified_source_scalars=sum(r['result']['exact_scalars']['parts'] for r in all_records),
                public_completion_equal_everywhere=True,rows={f.name:sha(f) for f in sorted((out/'cells').glob('*.json'))})
    fixed=out/'finished.json'
    if fixed.exists() and read(fixed)!=report:raise ValueError('Release verification receipt differs')
    if not fixed.exists():atomic(fixed,report)
    print('Verified',run,rec['split'],len(all_records),'cells',flush=True)

def main(mode):
    if Path(sys.executable).parent.parent.name!='genshin':raise RuntimeError('Expected genshin')
    torch.set_num_threads(2)
    if mode=='register':
        register();return
    if mode=='rehearse':
        import tempfile
        sys.path.insert(0,str(ROOT))
        from inference.export_selected import build
        name='strict_growth_1200_v012_s17'
        # Only the fixed development rehearsal may use this branch.
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
            package=Path(tmp);build(name,package)
            inspect(package,ROOT/'evaluation/v007/rehearsal_ordered_004',HERE/'development_rehearsal',False)
        return
    if not REG.is_file() or read(REG)!=json.loads(json.dumps(design())):
        raise ValueError('Verified release registration is required')
    with (HERE/'operation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('Waiting for completed formal scoring and selected deployment',flush=True)
        while not ((FORMAL/'finished.json').is_file() and POINTER.is_file()):
            time.sleep(30)
        link=read(POINTER)
        assert (ROOT/'deployment'/link['run']).resolve()==Path(link['directory']).resolve()
        inspect(Path(link['directory']),FORMAL,HERE/'verified',True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('register','wait','rehearse'))
    main(cli.parse_args().mode)
