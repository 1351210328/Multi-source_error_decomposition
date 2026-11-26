"""Test the frozen candidate on a separate family of anonymous perturbed six-axis designs."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import test_frozen as ev

HERE=Path(__file__).resolve().parent
PREVIOUS=ev.ROOT/'experiments/world_sources_v4/evaluation'
sys.path.insert(0,str(PREVIOUS))
from geometry_panel import Arm, installation

def main():
    reg=json.loads((HERE/'lock.json').read_bytes())
    ev.initialize(reg)
    spec=json.loads((PREVIOUS/'geometry_protocol.json').read_bytes())
    rng=np.random.default_rng(spec['geometry_seed'])
    rows=[]
    for g in range(spec['geometry_count']):
        arm=Arm(rng)
        for scene_id in range(spec['installations_per_geometry']):
            inputs,support,truth,total=installation(arm,rng)
            for b in spec['budgets']:
                pub=dict(inputs,support=support[:b])
                with torch.inference_mode():
                    old=ev.old(pub);new=ev.new(pub);off=ev.old.base_prediction(pub)
                assert torch.equal(old['total'],new['total'])
                for m,result in zip(ev.METHODS,(old,off,new)):
                    err=(result['parts'].double().numpy()-truth)
                    ok=np.abs(err)<=ev.limit
                    rows.append(dict(geometry=g,scene=scene_id,method=m,budget=b,n=len(truth),
                                sse=np.square(err).sum(0).tolist(),single=ok.sum(0).tolist(),
                                all_xyz=ok.all(1).reshape(-1,2,3).all(2).sum(0).tolist()))
    summary={}
    for method in ev.METHODS:
        subset=[r for r in rows if r['method']==method]
        summary[method]=dict(all_xyz=(np.sum([r['all_xyz'] for r in subset],0)/sum(r['n'] for r in subset)).tolist())
    (HERE/'transfer.json').write_text(json.dumps(dict(rows=rows,summary=summary),allow_nan=False))
    print(summary)
if __name__=='__main__':main()

