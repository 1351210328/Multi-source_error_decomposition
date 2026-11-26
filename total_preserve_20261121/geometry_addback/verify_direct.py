"""Independent coefficient lineage, structural replay and public API checks; no training."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import csv, hashlib, json
import numpy as np
import torch
from . import direct
from ..experts import evaluate as real
from rebuild_v7_20261121.training.link_residual import subset

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(1)
    coefs=json.loads((H/'coefficients.json').read_bytes())['values']
    orig=ROOT/'experiments/full_coverage_v2/runs/coverage_rebase_std17'
    old=torch.load(orig/'epoch_2.pt',weights_only=True,map_location='cpu')['state_dict']
    assert all(torch.equal(old[k],torch.tensor(v,dtype=old[k].dtype)) for k,v in coefs.items())
    locked=json.loads((ROOT/'rebuild_v7_20261121/training/data_lock.json').read_bytes())
    manifest=ROOT/'production/strict_v1/freeze_audit_v1/standard4300.jsonl'
    counts=Counter(r['robot_model'] for r in map(json.loads,manifest.read_text().splitlines()) if r['splits']['seen_model_scene_holdout']=='train')
    trained=int(json.loads((orig/'finished.json').read_bytes())['training_installations'])
    assert sum(counts.values())==trained
    overlap={m:counts[m] for m in locked['heldout_models']}; assert min(overlap.values())>0
    real.init('development')
    p,y,*_=real.source('UR5',64,17,'development','local')
    masked=direct.internal_total(None,p)
    direct.settings.cache_clear()
    with patch.object(Path,'read_bytes',side_effect=RuntimeError('unexpected file read for clean mode')):
        assert torch.equal(masked,direct.internal_total(None,p))
        clean=direct.clean_total(None,p)
    captures=[]
    default_fit=direct.fit
    def checkmat(a,y,r,c,i):
        assert float(torch.abs(a[:,:,6:9]).max())==0
        captures.append(int(torch.count_nonzero(a[:,:,12:15])));return default_fit(a,y,r,c,i)
    with patch.object(direct,'fit',checkmat): assert torch.equal(direct.internal_total(None,p),masked)
    assert len(captures)==2 and min(captures)>0
    idx=torch.randperm(len(p['query']['q']),generator=torch.Generator().manual_seed(664))[:21]
    orders=torch.randperm(len(p['observed']),generator=torch.Generator().manual_seed(779))
    changed=dict(p,query=subset(p['query'],idx),support=subset(p['support'],orders),observed=p['observed'][orders],angle_mask=p['angle_mask'][orders])
    permutation_difference=float((direct.internal_total(None,changed)-masked[idx]).abs().max())
    assert permutation_difference<=1e-5
    groups=direct.pose_groups(p['support']['q'])
    cv=list(direct.heldout_public(p));ids=sum([held for held,v in cv],[]);assert sorted(ids)==list(range(64))
    for held,v in cv:
        assert torch.equal(v['query']['q'],p['support']['q'][held])
        for g in groups:assert set(g).issubset(held) or set(g).isdisjoint(held)
    pairs=[]
    for role in ('development','test'):
        rows=json.loads((H/role/'cells.json').read_bytes());assert len(rows)==120
        pairs+=rows
    e=np.array([r['max_axis_gap_mm'] for r in pairs]);assert e.max()<3e-7
    summary={role:{r['arm']:{k:float(r[k]) for k in ('native_mae','clean_mae','internal_mae','packed_seconds')} for r in csv.DictReader((H/role/'scores.csv').open()) if r['budget']=='64'} for role in ('development','test')}
    info=dict(predeclared_files=json.loads((H/'lock.json').read_bytes()),native_comparisons=len(pairs),max_gap_mm=float(e.max()),mean_per_cell_abs_gap_mm=float(np.mean([r['mean_axis_gap_mm'] for r in pairs])),exact_query_cells=int((e==0).sum()),legacy_weights_identical_to=str((orig/'epoch_2.pt').relative_to(ROOT)),training_manifest=str(manifest.relative_to(ROOT)),legacy_train_count=trained,legacy_train_models=len(counts),six_model_overlap=overlap,dropped_columns='zero-based 6:9 in each weighted solve, empirical Bayes and output',unchanged_internal_rotations_nonzero=captures,clean_requires_no_legacy_file=True,permutation_subset_gap_mm=permutation_difference,holdout_verified_groups=len(groups),six_site_64=summary,files={str(p.relative_to(H)):sha(p) for p in (H/'direct.py',H/'parity.py',H/'coefficients.json',H/'geometry_prior.py',H/'verify_direct.py',H/'development/cells.json',H/'development/scores.csv',H/'test/cells.json',H/'test/scores.csv')})
    (H/'DIRECT_VERIFIED.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k not in ('files','six_site_64','predeclared_files')},indent=2))
if __name__=='__main__':main()
