"""Audit the accepted pooled axis-level position metric and research release."""
from pathlib import Path
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
ST=HERE.parent
ROOT=ST.parents[1]
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    marker=read(ROOT/'manifests/active_world_model.json');release=read(ST/'release.json');assert marker['release']==str((ST/'release.json').relative_to(ROOT))
    assert sha(ST/'release.json')==marker['release_sha256']
    assert sha(ROOT/release['checkpoint'])==release['checkpoint_sha256']
    assert all(sha(ST/p)==h for p,h in release['files_sha256'].items())
    locked=read(HERE/'lock.json');assert release['position_threshold_mm']==locked['position_mm']<.158004
    assert all(sha(Path(p))==h for p,h in locked['checksums'].items())
    vw=read(ROOT/'experiments/world_sources_v4/data/world_validation.json');assert vw['status']=='passed'
    dc=read(ROOT/'manifests/active_world_dataset.json');assert dc['frame']=='fixed workstation world'
    r=read(HERE/'results.json');assert r['identical_frozen_totals'] and r['budgets']==[8,16,32,64,128,256] and r['installations']==427
    p=read(HERE/'public_verification.json');assert p['support_actual_orientation_optional'] and p['base_rejected'] and p['total_identical']
    files=sorted((HERE/'scenes').glob('phys_*.npz'));assert len(files)==427
    count=np.zeros((6,4,3),np.int64);previous=count.copy();N=np.zeros(6,np.int64)
    for f in files:
        with np.load(f) as z:
            count+=z['count'][:,2,:,:3];previous+=z['count'][:,0,:,:3];N+=z['N']
    assert np.all(N==855965) and np.all(count.sum((1,2))>=6*N)
    assert count.sum()>=6*N.sum()
    pct_by_budget=count.sum((1,2))/(N*12)
    audit=dict(goal='At least half of all individual world-position-source-axis decisions over four sources and XYZ combined must have absolute residual <=0.158004 mm.',exact_requested_tolerance=.158004,strict_training_tolerance=locked['position_mm'],acceptance_rule='4 sources x 3 axes x each row-budget comparison; each occurrence weighted equally',strict_passing=int(count.sum()),passing_fraction_lower_bound=float(count.sum()/(12*N.sum())),denominator=int(12*N.sum()),distinct_records=int(N[0]),scored_budget_row_pairs=int(N.sum()),installations=427,represented_test_models=r['model_count'],by_budget_lower_bounds=pct_by_budget.tolist(),by_source_lower_bounds=(count.sum((0,2))/(3*N.sum())).tolist(),predecessor_lower_bound=float(previous.sum()/12/N.sum()),exact_total_same_on_test=True,source_sum_roundoff=r['max_source_sum_roundoff'],official_world_inventory=vw['datasets']['standard'],research_weights_sha256=release['checkpoint_sha256'],declared_after_candidate_was_locked=True)
    (HERE/'goal_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit['strict_passing'],audit['denominator'],audit['passing_fraction_lower_bound'])
if __name__=='__main__':main()

