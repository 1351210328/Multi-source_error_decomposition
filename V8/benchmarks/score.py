"""Matched 64-support benchmark and reference markers from the archived experiment."""
import json
from pathlib import Path
import numpy as np
from .bootstrap import paired_bootstrap
from V8.real import tasks
D=Path(__file__).resolve().parent
def main():
    gates=json.loads((D/'gates.json').read_bytes());res={}
    for a in ('UR5','R2700','R3100','R3330'):
        err=[];bt=[];rh=[];group=None
        for seed in tasks.SEEDS:
            name=tasks.key(a,64,seed,'local')+'.npz';path=tasks.H/'results/cells'/name
            with np.load(path) as new,np.load(D/'gtpn64'/name) as old:
                for k in ('support','query'):assert np.array_equal(old[k],new[k])
                np.testing.assert_allclose(old['truth'],new['truth'],rtol=0,atol=1e-10)
                if group is not None:assert np.array_equal(old['group'],group)
                group=old['group']
                err.append(new['total'][:,:3]-new['truth']);bt.append(old['gtpn']-old['truth']);rh.append(old['total'][:,:3]-old['truth'])
        g=paired_bootstrap(np.stack(err),np.stack(bt),group)
        res[a]=dict(paired_vs_gtpn=g,paired_gtpn_pass=bool(g['ratio_upper95']<=1.10),past_absolute_limit=gates[a],passed_past_absolute=bool(g['candidate_macro_mae_mm']<=gates[a]),paired_vs_original_v7=paired_bootstrap(np.stack(err),np.stack(rh),group))
    dest=D/'RESULTS.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(res,indent=2,allow_nan=False));tmp.replace(dest)
    print([(a,r['paired_gtpn_pass'],r['passed_past_absolute']) for a,r in res.items()])
if __name__=='__main__':main()

