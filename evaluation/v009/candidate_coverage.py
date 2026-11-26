"""Verify every designated real development matrix against its inputs, scorer and audited training result."""
import argparse
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
from selection_references import AXES,BUDGETS,SEEDS

CANDIDATES = [f'strict_growth_1200_v009_s{s}' for s in SEEDS]
CANDIDATES += ['strict_growth_1200_v011_s17']
CANDIDATES += [f'strict_growth_1200_v012_s{s}' for s in (17,29,41)]
CANDIDATES += [f'{stage}_{model}_s{s}' for model in ('v009','v012')
               for stage,seeds in [('strict_growth_2500',(17,41)),('strict_standard',SEEDS)] for s in seeds]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit_panel(run):
    folder = ROOT/'evaluation/v003/runs'/(run+'_dev')
    cfg = json.loads((folder/'config.json').read_text())
    assert cfg['split']=='development' and cfg['locked_freeze'] in (None, 'None')
    assert Path(cfg['python_executable']).resolve()==Path(sys.executable).resolve()
    for field, f in [('score_code_sha256','evaluation/v003/score_frozen.py'),
                     ('task_adapter_sha256','evaluation/v003/real_data.py'),
                     ('manifest_sha256','evaluation/v001/manifest.json')]:
        assert digest(ROOT/f)==cfg[field]
    proof = verify_completed(ROOT/'runs'/run)
    assert cfg['checkpoint_sha256']==proof['weights_sha256']['best.pt']
    targets = json.loads((ROOT/'evaluation/v001/manifest.json').read_text())['robots']
    path = folder/'metrics.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    expected=set(itertools.product(AXES,BUDGETS,SEEDS))
    assert len(rows)==len(expected)==80
    for row in rows:
        robot,n,s=row['robot'],row['budget'],row['seed']
        expected.remove((robot,n,s))
        local=targets[robot]
        with np.load(folder/f'{robot}_n{n}_s{s}.npz') as arr:
            assert list(arr['ids'])==local['partitions']['development']
            if 'support' in arr:
                assert list(arr['support'])==local['support_order'][str(s)][:n]
            mae=np.abs(arr['pred']-arr['truth']).mean(0)
            np.testing.assert_allclose(row['metrics']['mae_xyz'],mae,atol=1e-9,rtol=0)
            np.testing.assert_allclose(row['metrics']['macro_mae'],mae.mean(),atol=1e-9,rtol=0)
    return dict(metrics_path=str(path.relative_to(ROOT)),n_unique_cells=len(rows),
                score_code_sha256=cfg['score_code_sha256'],metrics_sha256=digest(path),
                manifest_sha256=cfg['manifest_sha256'],training_lineage=proof)

def main(follow):
    dest=HERE/'candidate_development_coverage.json'
    with (HERE/'candidate_coverage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panels={}
        while True:
            changed=False
            for run in CANDIDATES:
                source=ROOT/'evaluation/v003/runs'/(run+'_dev')
                if run not in panels and (source/'summary.json').exists():
                    panels[run]=audit_panel(run);changed=True;print('verified',run,flush=True)
            waiting=[name for name in CANDIDATES if name not in panels]
            if changed or not dest.exists():
                tmp=dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(expected_candidates=CANDIDATES,verified=panels,pending=waiting),indent=1)+'\n')
                os.replace(tmp,dest)
            if not follow or not waiting:return
            time.sleep(45)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    main(parser.parse_args().follow)
