"""Reproduce support-only proximal-angle gate at six budgets and both grouped folds."""
from pathlib import Path
import sys, json
import numpy as np
import torch
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parents[1]))
from rebuild_v7_20261121.training.bridge import subsets,stable
from total_preserve_20261121.physical.candidate import proximal_spread,applicable

def main():
    by={}
    for rec in [json.loads(s) for s in (H/'plan.jsonl').read_text().splitlines()]:
        sid=rec['scene_id']; role=rec['role'];seen=[]
        with np.load(H/'arrays'/(sid+'.npz')) as z:
            scene={'pose':z['row_pose'],'mass':z['row_mass'],'geom':{'q':torch.from_numpy(z['q_cmd_deg'])}}
        for b in (8,16,32,64,128,256):
            folds=subsets(scene,b,stable(sid,'local-native-evaluation'))
            assert np.array_equal(np.sort(np.concatenate([q for s,q in folds])),np.arange(len(scene['pose'])))
            for f,(s,q) in enumerate(folds):
                row={'q':scene['geom']['q'][scene['pose'][s]]}
                median,p90=proximal_spread(row)
                seen.append({'budget':b,'fold':f,'xyz_median_rad':median,'xyz_p90_rad':p90,'active':bool(applicable(row)), 'nquery':len(q)})
        by[sid]={'role':role,'model':rec['model'],'folds':seen}
    totals={r:{str(b):sum(x['active'] for v in by.values() if v['role']==r for x in v['folds'] if x['budget']==b) for b in (8,16,32,64,128,256)} for r in ('development','test')}
    o={'intervals':totals,'available_folds_per_role_budget':24,'sites':by}
    (H/'support_gate_coverage.json').write_text(json.dumps(o,indent=2)+'\n')
    print(totals,flush=True)

if __name__=='__main__':main()

