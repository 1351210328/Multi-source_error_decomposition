"""Compare the locked predictor under a different simulated error mechanism and novel geometries."""
import json,sys
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parents[1];G=R/'experiments/world_sources_v4/evaluation';sys.path[:0]=[str(R),str(G)]
from geometry_panel import Arm,installation
from experiments.marginal_hits_v7.predict_world import load_predictor
from inference.predict import FrozenScenePredictor
V=R/'experiments/source_identification_v6/mechanics/load_gate'
def main():
    torch.set_num_threads(1);base=FrozenScenePredictor(V/'best.pt').model.eval();new=load_predictor().model.eval()
    spec=json.loads((G/'geometry_protocol.json').read_bytes());rng=np.random.default_rng(spec['geometry_seed']);pieces=[]
    with torch.inference_mode():
        for g in range(spec['geometry_count']):
            arm=Arm(rng)
            for i in range(spec['installations_per_geometry']):
                inputs,support,truth,total=installation(arm,rng)
                for b in spec['budgets']:
                    x=dict(inputs,support=support[:b]);old=base(x);mod=new(x)
                    if not torch.equal(old['total'],mod['total']):raise ArithmeticError('changed total')
                    hits=[];sse=[]
                    for out in (old,mod):
                        e=out['parts'][:,:,:3].double().numpy()-truth[:,:,:3];hits.append((abs(e)<=.158004).sum((0,2)).tolist());sse.append(np.square(e).sum((0,2)).tolist())
                    pieces.append(dict(geom=g,install=i,budget=b,n=len(truth),hits=hits,sse=sse))
    n=sum(s['n'] for s in pieces);hh=np.asarray([s['hits'] for s in pieces]).sum(0);ss=np.asarray([s['sse'] for s in pieces]).sum(0)
    doc={'cases':pieces,'hits':hh.sum(1).tolist(),'trials':12*n,'pooled':(hh.sum(1)/(12*n)).tolist(),'by_source':(hh/(3*n)).tolist(),'by_source_rms':np.sqrt(ss/n).tolist(),'all_frozen_totals_equal':True,'basis':str(G/'geometry_protocol.json'),'used_for_selection':False}
    (H/'evaluation/transfer.json').write_text(json.dumps(doc,indent=2)+'\n');print(doc['pooled'],flush=True)
if __name__=='__main__':main()

