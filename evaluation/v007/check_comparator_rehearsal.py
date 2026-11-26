"""Compare three co-resident snapshots to three fresh interpreter predictions on the same development task."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'rehearsal_ordered_004'
def independent(name):
    sys.path.insert(0,str(HERE.parent/'v003'))
    sys.path.insert(0,str(ROOT))
    from inference.observability import ordered_inputs
    import torch
    from real_data import frozen_manifest,read_records,task_input
    from score_frozen import load_model
    torch.set_num_threads(2)
    data=read_records()['UR5']
    robot=frozen_manifest()['UR5']
    inputs=task_input('UR5',robot['support_order']['17'][:8],robot['partitions']['development'],data)
    path=ROOT/'runs'/name
    model=load_model(path/'code',path/'best.pt')
    with torch.inference_mode():
        pred=model(ordered_inputs(inputs))
        reversed_input=dict(inputs,support=list(reversed(inputs['support'])))
        permuted=model(ordered_inputs(reversed_input))
        assert len(pred['total'])==len(inputs['query'])
        for key in ('total','parts'):
            if key in pred:
                assert torch.equal(pred[key],permuted[key]), (name,key)
    result=dict(total=pred['total'][:,:3].tolist(),heads=sorted(pred),reordering_equal=True)
    print(json.dumps(result,allow_nan=False))

def check():
    rec=json.loads((OUT/'receipt.json').read_text())
    assert rec['split']=='development'
    names={'candidate':rec['run'],**rec['matched_controls']['names']}
    evidence={}
    with np.load(OUT/'jobs/UR5_n8_s17/results.npz') as combined:
        for label,name in names.items():
            cmd=[sys.executable,__file__,name]
            fresh=json.loads(subprocess.check_output(cmd,cwd=ROOT,text=True))
            assert ('parts' in fresh['heads'])==(label!='set_total')
            np.testing.assert_array_equal(combined[label],fresh['total'])
            evidence[label]=dict(run=name,independent_max_abs_mm=0.0,heads=fresh['heads'],reordering_equal=fresh['reordering_equal'])
    extra='strict_growth_1200_v009_s17'
    v009=json.loads(subprocess.check_output([sys.executable,__file__,extra],cwd=ROOT,text=True))
    assert v009['reordering_equal']
    evidence['extra_v009_reordering_check']={'run':extra,'reordering_equal':True}
    paired=json.loads((OUT/'paired64.json').read_text())
    assert all({'set_total','set_parts'}<=v.keys() for v in paired.values())
    batches=json.loads((OUT/'seed_metrics.json').read_text())
    for label in ('set_total','set_parts'):
        assert len([r for r in batches if r['method']==label])==8
    # Exercise the formal selection checks only with a temporary development fixture.
    # This does not invoke register, create the official directory or score any test row.
    import tempfile
    import matched_controls
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        matched_controls.SELECTION=Path(tmp)/'fixture.json'
        matched_controls.SELECTION.write_text(json.dumps(dict(run='different_candidate',checkpoint='',matched_baselines={},audit={})))
        try:
            matched_controls.bind(rec['run'],rec['training_lineage_audit']['proof'],None,True)
        except ValueError:
            rejected=True
        else:
            rejected=False
        assert rejected
    report={'split':'development','independent_predictions':evidence,'complete_comparison_cells_per_control':8,
            'paired_64_robots':list(paired),'incompatible_study_selection_rejected':True}
    (HERE/'rehearsal_ordered_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=1))
if __name__=='__main__':
    independent(sys.argv[1]) if len(sys.argv)>1 else check()
